//! Detect a shimmy already listening on the address a new `shimmy serve` wants,
//! and hand a model over to it instead of starting a second server.

use anyhow::{anyhow, Context as _, Result};
use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;

/// What is listening on an address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Listener {
    /// Nothing accepts connections there.
    Free,
    /// A shimmy server, with its version.
    Shimmy { version: String },
    /// Something else.
    Other,
}

/// Loopback form of `addr` (a wildcard bind is reached through loopback).
pub fn reachable(addr: SocketAddr) -> SocketAddr {
    let mut a = addr;
    if a.ip().is_unspecified() {
        a.set_ip(if a.is_ipv4() {
            std::net::Ipv4Addr::LOCALHOST.into()
        } else {
            std::net::Ipv6Addr::LOCALHOST.into()
        });
    }
    a
}

fn client(timeout: Duration) -> Result<reqwest::Client> {
    // Never route loopback calls through a configured HTTP proxy.
    reqwest::Client::builder()
        .no_proxy()
        .timeout(timeout)
        .build()
        .context("cannot create HTTP client")
}

fn with_key(req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    match std::env::var("SHIMMY_API_KEY") {
        Ok(key) if !key.is_empty() => req.bearer_auth(key),
        _ => req,
    }
}

/// Probe `addr`: free, a shimmy (`GET /health` says `service: shimmy`), or other.
pub async fn probe(addr: SocketAddr) -> Listener {
    let addr = reachable(addr);
    let connected = tokio::time::timeout(
        Duration::from_millis(500),
        tokio::net::TcpStream::connect(addr),
    )
    .await;
    if !matches!(connected, Ok(Ok(_))) {
        return Listener::Free;
    }
    let Ok(client) = client(Duration::from_secs(3)) else {
        return Listener::Other;
    };
    let health = match client.get(format!("http://{addr}/health")).send().await {
        Ok(r) => r.json::<serde_json::Value>().await.ok(),
        Err(_) => None,
    };
    match health {
        Some(h) if h["service"] == "shimmy" => Listener::Shimmy {
            version: h["version"].as_str().unwrap_or("?").to_string(),
        },
        _ => Listener::Other,
    }
}

/// Ask the shimmy at `addr` to load `path`; returns the model name it serves it as
/// and the load time reported back.
pub async fn hand_over(addr: SocketAddr, path: &Path) -> Result<(String, Option<u64>)> {
    let addr = reachable(addr);
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let response = with_key(
        client(Duration::from_secs(15 * 60))?
            .post(format!("http://{addr}/api/models/load"))
            .json(&serde_json::json!({ "path": absolute })),
    )
    .send()
    .await
    .context("the running shimmy did not answer")?;
    let status = response.status();
    let body: serde_json::Value = response.json().await.unwrap_or_default();
    if !status.is_success() {
        let msg = body["error"]["message"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| status.to_string());
        return Err(anyhow!(msg));
    }
    let name = body["model"].as_str().unwrap_or_default().to_string();
    Ok((name, body["loaded"]["load_ms"].as_u64()))
}

/// Ask a yes/no question on the terminal; `default` when stdin is not a terminal or
/// the answer is empty.
pub fn confirm(question: &str, default: bool) -> bool {
    use std::io::{BufRead, IsTerminal, Write};
    if !std::io::stdin().is_terminal() {
        return default;
    }
    print!("{question} [{}] ", if default { "Y/n" } else { "y/N" });
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line).is_err() {
        return default;
    }
    match line.trim().to_ascii_lowercase().as_str() {
        "" => default,
        a => a.starts_with('y'),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_closed_port_is_free_and_a_plain_listener_is_other() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        // Accepts connections but never answers HTTP. (Async accept: a blocking one
        // would stall the test runtime and the probe with it.)
        let server = tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                drop(stream);
            }
        });
        assert_eq!(probe(addr).await, Listener::Other);
        server.abort();
        let _ = server.await; // the listener is closed once the task is gone
        assert_eq!(probe(addr).await, Listener::Free);
    }

    #[test]
    fn wildcard_binds_are_probed_on_loopback() {
        let a: SocketAddr = "0.0.0.0:11435".parse().unwrap();
        assert_eq!(reachable(a), "127.0.0.1:11435".parse().unwrap());
        let b: SocketAddr = "192.168.1.5:9000".parse().unwrap();
        assert_eq!(reachable(b), b);
    }
}
