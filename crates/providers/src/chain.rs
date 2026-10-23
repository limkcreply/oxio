//! Fallback chain expressed as a composing `Provider`: try providers in order,
//! fall to the next on failure. This is how "local primary + API fallback"
//! (and home-mesh resilience) is realized - the kernel never learns about
//! fallback; it just calls one provider.

use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;
use oxio_core::{Ctx, OxioError, Provider, Request, Response, Result, StreamEvent};

pub struct ChainProvider {
    name: String,
    chain: Vec<Arc<dyn Provider>>,
}

impl ChainProvider {
    pub fn new(chain: Vec<Arc<dyn Provider>>) -> Self {
        Self {
            name: "chain".to_string(),
            chain,
        }
    }
}

/// Cancellation and timeout are user/kernel intent, not provider failure - never
/// fall through on them.
fn is_terminal(e: &OxioError) -> bool {
    matches!(e, OxioError::Cancelled | OxioError::Timeout)
}

/// Every endpoint that was tried, each with what it said. Reporting only the final
/// failure names an endpoint the user never chose and says nothing about the one they
/// did, so a chain of several reports all of them. A single failure is returned as-is:
/// there is nothing to disambiguate and its type is worth keeping.
fn chain_error(mut failures: Vec<(String, OxioError)>) -> OxioError {
    match failures.len() {
        0 => OxioError::NoProvider,
        1 => failures.remove(0).1,
        n => {
            let detail = failures
                .iter()
                .map(|(name, e)| format!("{name}: {e}"))
                .collect::<Vec<_>>()
                .join("; ");
            OxioError::Provider(format!("all {n} endpoints failed - {detail}"))
        }
    }
}

#[async_trait]
impl Provider for ChainProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(&self, req: Request, ctx: &Ctx) -> Result<Response> {
        let mut failures = Vec::new();
        for p in &self.chain {
            match p.complete(req.clone(), ctx).await {
                Ok(r) => return Ok(r),
                Err(e) if is_terminal(&e) => return Err(e),
                Err(e) => failures.push((p.name().to_string(), e)),
            }
        }
        Err(chain_error(failures))
    }

    async fn stream(
        &self,
        req: Request,
        ctx: &Ctx,
    ) -> Result<BoxStream<'static, Result<StreamEvent>>> {
        // Fall through only on failure to ESTABLISH the stream; once a provider
        // is streaming we are committed to it.
        let mut failures = Vec::new();
        for p in &self.chain {
            match p.stream(req.clone(), ctx).await {
                Ok(s) => return Ok(s),
                Err(e) if is_terminal(&e) => return Err(e),
                Err(e) => failures.push((p.name().to_string(), e)),
            }
        }
        Err(chain_error(failures))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxio_core::{Message, Params, Role, StopReason, Usage};

    struct Fixed(&'static str);
    #[async_trait]
    impl Provider for Fixed {
        fn name(&self) -> &str {
            "fixed"
        }
        async fn complete(&self, _req: Request, _ctx: &Ctx) -> Result<Response> {
            Ok(Response {
                message: Message::text(Role::Assistant, self.0),
                usage: Usage::default(),
                stop_reason: StopReason::EndTurn,
            })
        }
    }

    enum Kind {
        Down,
        Cancelled,
    }
    struct Err_(Kind);
    #[async_trait]
    impl Provider for Err_ {
        fn name(&self) -> &str {
            "err"
        }
        async fn complete(&self, _req: Request, _ctx: &Ctx) -> Result<Response> {
            Err(match self.0 {
                Kind::Down => OxioError::Provider("boom".into()),
                Kind::Cancelled => OxioError::Cancelled,
            })
        }
    }

    fn req() -> Request {
        Request {
            model: "m".into(),
            messages: vec![Message::text(Role::User, "hi")],
            tools: vec![],
            params: Params::default(),
        }
    }

    #[tokio::test]
    async fn falls_through_to_next_on_failure() {
        let chain = ChainProvider::new(vec![
            Arc::new(Err_(Kind::Down)),
            Arc::new(Fixed("from second")),
        ]);
        let r = chain.complete(req(), &Ctx::default()).await.unwrap();
        assert_eq!(r.message.as_text(), "from second");
    }

    #[tokio::test]
    async fn cancellation_does_not_fall_through() {
        let chain = ChainProvider::new(vec![
            Arc::new(Err_(Kind::Cancelled)),
            Arc::new(Fixed("should not reach")),
        ]);
        let e = chain.complete(req(), &Ctx::default()).await.unwrap_err();
        assert!(matches!(e, OxioError::Cancelled));
    }

    struct NamedErr(&'static str, &'static str);
    #[async_trait]
    impl Provider for NamedErr {
        fn name(&self) -> &str {
            self.0
        }
        async fn complete(&self, _req: Request, _ctx: &Ctx) -> Result<Response> {
            Err(OxioError::Provider(self.1.to_string()))
        }
    }

    #[tokio::test]
    async fn every_failed_endpoint_is_named_not_only_the_last() {
        let chain = ChainProvider::new(vec![
            Arc::new(NamedErr("picked", "connection refused")),
            Arc::new(NamedErr("other", "cannot resolve host")),
        ]);
        let e = chain.complete(req(), &Ctx::default()).await.unwrap_err();
        let msg = e.to_string();
        // Naming only the last would point at an endpoint the user never selected.
        assert!(msg.contains("picked"), "got: {msg}");
        assert!(msg.contains("connection refused"), "got: {msg}");
        assert!(msg.contains("other"), "got: {msg}");
        assert!(msg.contains("2 endpoints failed"), "got: {msg}");
    }

    #[tokio::test]
    async fn a_lone_failure_passes_through_unchanged() {
        let chain = ChainProvider::new(vec![Arc::new(NamedErr("only", "connection refused"))]);
        let e = chain.complete(req(), &Ctx::default()).await.unwrap_err();
        assert!(matches!(&e, OxioError::Provider(m) if m == "connection refused"));
    }

    #[tokio::test]
    async fn an_empty_chain_reports_no_provider_not_a_borrowed_error() {
        let chain = ChainProvider::new(vec![]);
        let e = chain.complete(req(), &Ctx::default()).await.unwrap_err();
        assert!(matches!(e, OxioError::NoProvider));
    }
}
