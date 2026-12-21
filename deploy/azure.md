# Deploying to Azure Container Apps

These commands create resources that can cost money. Check the current pricing for Container Apps
and Azure Database for PostgreSQL first, and set a budget alert on the subscription.
The commands are for bash (Azure Cloud Shell works). Delete everything with
`az group delete --name dispute-rag`.

## 1. Database

```bash
az login
RG=dispute-rag LOC=eastus APP=dispute-rag-api PG=dispute-rag-$RANDOM
read -rs -p "New database password (letters and numbers): " PGPASS
az group create -n $RG -l $LOC
az postgres flexible-server create -g $RG -n $PG -l $LOC --version 16 \
  --tier Burstable --sku-name Standard_B1ms --storage-size 32 \
  --admin-user ragadmin --admin-password "$PGPASS" --public-access 0.0.0.0
az postgres flexible-server parameter set -g $RG --server-name $PG --name azure.extensions --value vector
az postgres flexible-server db create -g $RG --server-name $PG --database-name rag
```

`--public-access 0.0.0.0` lets services inside Azure reach the server, which includes other
customers' services, so use a long random password. A private network is the stricter option.

## 2. Container image

Push this repo to GitHub. The first image comes from your own machine or Cloud Shell
(`docker build -t ghcr.io/<user>/dispute-rules-rag:first .` then `docker push`), after
`docker login ghcr.io`. In GitHub, set the package's visibility to public, and under "Manage Actions
access" check that this repository has write access.

## 3. Container app

```bash
az containerapp env create -g $RG -n dispute-rag-env -l $LOC
az containerapp create -g $RG -n $APP --environment dispute-rag-env \
  --image ghcr.io/<user>/dispute-rules-rag:first --target-port 8000 --ingress external \
  --min-replicas 0 --max-replicas 1 \
  --secrets db-url="postgresql://ragadmin:$PGPASS@$PG.postgres.database.azure.com:5432/rag?sslmode=require" \
  --env-vars DATABASE_URL=secretref:db-url
az containerapp show -g $RG -n $APP --query properties.configuration.ingress.fqdn -o tsv
```

With zero minimum replicas the first request after idle time is slow.

## 4. Deploy from GitHub Actions

Create an app registration with a federated credential for this repo's `main` branch and give it
the Contributor role on the resource group only
([Microsoft's guide](https://learn.microsoft.com/azure/developer/github/connect-from-azure-openid-connect)).
Then, in the repository settings:

- Secrets: `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`
- Variables: `AZURE_APP`, `AZURE_RG`, and `AZURE_DEPLOY` set to `true`

Every push to `main` then deploys, but only after tests, both eval runs and the image check pass.
