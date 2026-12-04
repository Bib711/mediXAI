# API contracts

The first contract is `GET /api/v1/health`.

```json
{
  "service": "medixai-api",
  "status": "ok",
  "api_version": "v1",
  "environment": "development"
}
```

This describes service availability, not a clinical prediction.
