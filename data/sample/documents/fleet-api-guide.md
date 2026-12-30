# Fleet API Guide

The Fleet API lets customers send jobs to robots and read their state.

## Authentication

Each request needs an access token in the Authorization header. Tokens are created in the Fleet console and expire after 90 days. A token has one of two scopes: read or operate. Only tokens with the operate scope can start or cancel jobs.

## Rate limits

The API accepts 600 requests per minute per token. When the limit is exceeded, the API answers with status 429 and a Retry-After header. Bulk job creation counts as one request and accepts up to 200 jobs. Clients should not poll robot state more than once per second.

## Webhooks

Webhooks deliver events such as job.completed, job.failed and robot.stopped. A receiver must answer with a 2xx status within 10 seconds. Failed deliveries are retried 8 times over 24 hours with growing intervals. Every webhook is signed with HMAC-SHA256, and the signature is sent in the X-Halden-Signature header.

## Versions

The version is part of the path, for example /v3/jobs. An old version stays available for 18 months after its successor is released. Breaking changes are announced in the developer newsletter at least 6 months in advance.

## Data retention

Job history is available through the API for 13 months. Older records can be requested as an export from support.
