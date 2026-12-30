# Incident Response Runbook

This runbook is for engineers on call for the Halden fleet cloud. It covers service outages, not office security.

## Severity levels

A SEV1 incident means that robots at a customer site have stopped or that customer data is at risk. A SEV2 incident means a major feature is degraded but robots keep working. A SEV3 incident is a minor fault with a workaround. The person who opens the incident picks the level, and the incident commander may change it.

## Response times

The on-call engineer must acknowledge a SEV1 page within 5 minutes, and a SEV2 page within 20 minutes. SEV3 incidents are handled during working hours. If a page is not acknowledged in time, it escalates to the secondary engineer, then to the engineering manager.

## Communication

During a SEV1 incident the incident commander posts a status update every 30 minutes. For SEV2 the interval is 2 hours. Customers are informed through the status page, never through personal email. The commander is the only person who may declare the incident resolved.

## Afterwards

Every SEV1 and SEV2 incident needs a written postmortem within 5 working days. The postmortem is blameless and lists the timeline, root cause and follow-up actions. Follow-up actions from a SEV1 must be finished within 30 days. Postmortems are stored in the Lantern wiki.
