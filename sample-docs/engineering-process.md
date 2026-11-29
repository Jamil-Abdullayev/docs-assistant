# Engineering process (sample)

This is sample data for trying the assistant. It describes a fictional company.

## Code review

Every change goes through a merge request in GitLab. A merge request needs one approval from another engineer and a green pipeline before it can be merged. Nobody pushes directly to the main branch.

## Deploys

Merging to main deploys to the staging environment automatically. Production deploys are approved by the tech lead after code review and are started manually from the GitLab pipeline. Production deploys do not happen on Fridays after 15:00.

## Incidents

If production is down, post in the #incidents channel and call the engineer on duty. The on-duty schedule is pinned in that channel. After every incident the engineer on duty writes a short report within two working days: what happened, why, and what will prevent it next time.

## Security

Secrets are stored in the GitLab CI variables and never committed to the repository. Access to production servers is granted by the tech lead and reviewed every quarter.
