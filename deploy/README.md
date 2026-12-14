# Deploying RetainIQ: API on an Azure VM, dashboard on Firebase Hosting

```
Browser ──https──▶ Firebase Hosting (React dashboard, static files)
   │
   └─────https──▶ Azure VM: nginx (TLS, Let's Encrypt) ──▶ API ──▶ Postgres
                                                          └──▶ Redis ◀── Celery worker
```

The dashboard is built with `VITE_API_BASE=https://<api-domain>` and calls the API directly.
The API only accepts browser requests from the origins listed in `CORS_ORIGINS`.

## 1. Azure VM

1. **Size.** The stack needs about 2.5 GB of RAM: two backend containers with the models,
   plus Postgres and Redis. Use **Ubuntu 24.04, B2s (2 vCPU, 4 GB)** or larger. An existing VM
   is fine if `free -h` shows that much available.
2. **Network security group.** Allow inbound **TCP 80 and 443** (and 22 for SSH). Port 80 is
   needed for the Let's Encrypt challenge and redirects to HTTPS.
3. **DNS name.** Public IP → *Configuration* → *DNS name label*, e.g. `retainiq-api`. The domain
   becomes `retainiq-api.<region>.cloudapp.azure.com`. A custom domain with an A record works
   too.
4. **Docker.** Over SSH:
   ```sh
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker $USER && newgrp docker
   ```

## 2. Code, models and data

The trained models (`models/`, 64 MB) and the dataset are not in git. Clone the repository on
the VM and copy them from the machine that trained them:

```sh
# on the VM
git clone https://github.com/anushka03072005-adsul/Chrun-Prediction.git retainiq && cd retainiq
# on your machine, from the project folder
scp -r models data/raw <user>@<api-domain>:~/retainiq/
```

On the VM, `data/raw` must end up as `~/retainiq/data/raw/`; move it there if scp put it
elsewhere. Copying the models (rather than retraining on the VM) means the API serves exactly
the model described in `reports/`.

## 3. Configure and start

```sh
cp deploy/.env.prod.example deploy/.env.prod
nano deploy/.env.prod        # API_DOMAIN, LETSENCRYPT_EMAIL, CORS_ORIGINS, POSTGRES_PASSWORD, GROQ_API_KEY
sh deploy/init-letsencrypt.sh                 # builds, starts and gets the HTTPS certificate
alias prod='docker compose -f deploy/docker-compose.prod.yml --env-file deploy/.env.prod'
prod up -d                                    # everything, including certificate renewal
prod run --rm api python -m app.seed          # optional demo data: the held-out test customers
curl https://<api-domain>/health
```

Test the certificate setup first with `STAGING=1 sh deploy/init-letsencrypt.sh`, because Let's
Encrypt limits real certificates to 5 per week per domain. Then run it again without `STAGING`.

## 4. Firebase Hosting (dashboard)

On your machine, in `frontend/`:

```sh
npm install -g firebase-tools
firebase login
firebase use --add                     # choose or create the Firebase project
echo "VITE_API_BASE=https://<api-domain>" > .env.production
npm ci && npm run build
firebase deploy --only hosting
```

The site is served at `https://<project>.web.app`. Put that origin (and
`https://<project>.firebaseapp.com`) in `CORS_ORIGINS` on the VM, then run `prod up -d api` to
apply it.

## 5. Updating

```sh
git pull && prod up -d --build                                       # API (VM)
npm run build && firebase deploy --only hosting                      # dashboard (frontend/)
```

New models: copy the new `models/` to the VM and run `prod restart api worker`.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Dashboard shows "Cannot reach the RetainIQ API" | Open `https://<api-domain>/health` in the browser; check `CORS_ORIGINS` matches the site's origin exactly |
| Certificate request fails | Ports 80/443 open in the NSG; the DNS name resolves to the VM (`nslookup <api-domain>`) |
| Ask page answers with "agent unavailable" | `GROQ_API_KEY` is set in `deploy/.env.prod`; `prod up -d api` |
| Logs | `prod logs -f api worker proxy` |
