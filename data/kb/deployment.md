# Deployment Guide
## Release strategy
Orbit deploys use a blue-green strategy: the new version receives traffic only after health checks pass.
## Rollback
Run `orbit rollback` to revert to the previous version. A rollback completes in about 5 minutes and does not drop in-flight requests.
