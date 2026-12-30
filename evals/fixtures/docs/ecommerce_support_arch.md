# CartStream Customer Support Platform Spec

## Company & Stack
- **Company**: CartStream (mid-market D2C e-commerce brand, 45k monthly support tickets).
- **Stack**: TypeScript (Node.js) storefront + Python microservices, Zendesk, Shopify Admin API, PostgreSQL, Qdrant vector DB.
- **Hosting**: GCP Cloud Run.
- **Team**: 4 full-stack engineers (strong TypeScript, intermediate Python).

## Target Agent Capabilities
1. Answer order status, return policy, and warranty questions grounded in help-center Markdown docs.
2. Look up live order/shipment status via Shopify API.
3. Process automatic refunds up to \$75; escalate anything higher or VIP accounts to a human Zendesk agent.

## Constraints
- Latency: < 4 seconds time-to-first-token for chat responses.
- Cost: < \$0.02 average per resolved ticket.
- Needs A/B evaluation and prompt versioning before rolling out changes.
