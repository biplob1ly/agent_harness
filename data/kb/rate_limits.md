# API Rate Limits
## Limits by plan
The Free plan allows 60 requests per minute. The Pro plan allows 600 requests per minute. Enterprise limits are negotiated.
## Exceeding limits
Requests over the limit receive HTTP 429 with a Retry-After header. Clients should use exponential backoff with jitter.
