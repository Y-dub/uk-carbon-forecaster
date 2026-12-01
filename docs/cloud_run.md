# Deploying to Google Cloud Run

The same Docker image that runs on Render deploys to Cloud Run unchanged. Cloud Build builds it (the
Dockerfile trains the model on the latest data during the build), Artifact Registry stores it, and Cloud
Run serves it, scaling to zero when idle.

**Cost.** This fits within Google Cloud's free tier for a portfolio service: Cloud Run's monthly free
requests and compute, 120 free Cloud Build minutes a day, and 0.5 GB of free Artifact Registry storage.
Google still requires a billing account with a card. Set a budget alert (step 2) so nothing surprises you.

## 1. One-off setup on your machine

```bash
brew install --cask google-cloud-sdk     # macOS; other platforms: cloud.google.com/sdk/docs/install
gcloud init                              # log in and pick or create a project
gcloud auth application-default login
```

## 2. Project and budget

1. In the [Cloud Console](https://console.cloud.google.com/), create a project, for example
   `uk-carbon-forecaster`, and note its **project ID**.
2. Link a billing account: **Billing**, then **Link a billing account**.
3. Add a budget alert: **Billing**, then **Budgets & alerts**, **Create budget**. Use £5 with email alerts
   at 50%, 90% and 100%.

## 3. Deploy

```bash
PROJECT_ID=your-project-id ./deploy/cloud-run/deploy.sh
```

The script:
1. enables the Cloud Run, Cloud Build and Artifact Registry APIs
2. creates an image repository
3. builds and trains in Cloud Build (about 5–10 minutes)
4. deploys to `europe-west2` (London) with 1 GiB memory, scaling from 0 to 2 instances
5. prints the service URL and calls `/health`

Check it:

```bash
curl https://<service-url>/health
curl https://<service-url>/monitoring
```

**Permissions on new projects.** Cloud Build runs as the project's default compute service account,
which new projects create without build roles. The script grants it `roles/cloudbuild.builds.builder`.
That role covers reading the uploaded source, pushing to Artifact Registry and writing logs. If a build
still fails with `storage.objects.get` denied, grant it yourself, wait a minute and rerun:

```bash
PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format 'value(projectNumber)')
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member "serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role roles/cloudbuild.builds.builder
```

## 4. Optional: weekly redeploys from GitHub Actions (keyless)

`.github/workflows/deploy-cloud-run.yml` rebuilds and redeploys every Monday, which retrains the model. It
authenticates with Workload Identity Federation, so no service-account key is stored in GitHub.

```bash
PROJECT_ID=your-project-id
REPO=Y-dub/uk-carbon-forecaster
SA=github-deployer@${PROJECT_ID}.iam.gserviceaccount.com
PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format 'value(projectNumber)')

gcloud iam service-accounts create github-deployer --project $PROJECT_ID
for ROLE in roles/run.admin roles/cloudbuild.builds.editor roles/artifactregistry.writer \
            roles/iam.serviceAccountUser roles/storage.admin roles/serviceusage.serviceUsageConsumer; do
  gcloud projects add-iam-policy-binding $PROJECT_ID --member "serviceAccount:$SA" --role $ROLE
done

gcloud iam workload-identity-pools create github --project $PROJECT_ID --location global
gcloud iam workload-identity-pools providers create-oidc github --project $PROJECT_ID \
  --location global --workload-identity-pool github \
  --issuer-uri https://token.actions.githubusercontent.com \
  --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition "assertion.repository=='${REPO}'"
gcloud iam service-accounts add-iam-policy-binding $SA --project $PROJECT_ID \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/github/attribute.repository/${REPO}"

echo "GCP_WORKLOAD_IDENTITY_PROVIDER = projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/github/providers/github"
echo "GCP_SERVICE_ACCOUNT            = $SA"
```

In GitHub, go to **Settings**, then **Secrets and variables**, then **Actions**, and add:
- **Secrets:** `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT` (the two values printed above)
- **Variable:** `GCP_PROJECT_ID`

Then run the workflow once from the Actions tab.

## 5. Point monitoring at Cloud Run

Set the repository variable `MONITOR_URL` to the Cloud Run URL. The daily **Model monitoring** workflow
then checks that service instead of Render.
