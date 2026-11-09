//! Built-in chat page served at `/` and `/chat`.
//!
//! A single self-contained HTML file (no external assets, works offline) that
//! talks to `/api/models` and `/v1/chat/completions` on the same origin.

use axum::{
    http::header,
    response::{Html, IntoResponse},
};

const CHAT_HTML: &str = include_str!("webui/chat.html");

/// Paths that serve the page. They carry no data, so they are reachable without
/// credentials; the page asks for the API key and sends it on its own requests.
pub const PATHS: [&str; 2] = ["/", "/chat"];

pub async fn chat_page() -> impl IntoResponse {
    (
        [
            (header::CACHE_CONTROL, "no-cache"),
            // The page only needs its own inline code and same-origin fetches.
            (
                header::CONTENT_SECURITY_POLICY,
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; \
                 connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; \
                 frame-ancestors 'none'",
            ),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        Html(CHAT_HTML),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_is_self_contained() {
        assert!(CHAT_HTML.contains("/v1/chat/completions"));
        assert!(CHAT_HTML.contains("/api/models"));
        for external in ["http://", "https://", "src=\"//", "href=\"//"] {
            assert!(!CHAT_HTML.contains(external), "page references {external}");
        }
    }
}
