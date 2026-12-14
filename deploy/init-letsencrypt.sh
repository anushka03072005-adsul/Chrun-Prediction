#!/bin/sh
# First-time HTTPS setup on the VM. nginx cannot start without a certificate, and Let's Encrypt
# cannot issue one until nginx answers the challenge, so: start nginx with a temporary
# self-signed certificate, request the real one, then reload nginx.
#
# Usage (from the repository root, after filling in deploy/.env.prod):
#   sh deploy/init-letsencrypt.sh            # real certificate
#   STAGING=1 sh deploy/init-letsencrypt.sh  # Let's Encrypt staging (for testing; not trusted)
set -eu

ENV_FILE=deploy/.env.prod
COMPOSE="docker compose -f deploy/docker-compose.prod.yml --env-file $ENV_FILE"

[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE (copy deploy/.env.prod.example)"; exit 1; }
# shellcheck disable=SC1090
. "./$ENV_FILE"
: "${API_DOMAIN:?set API_DOMAIN in $ENV_FILE}"
: "${LETSENCRYPT_EMAIL:?set LETSENCRYPT_EMAIL in $ENV_FILE}"
LIVE="/etc/letsencrypt/live/$API_DOMAIN"

echo "1/4 temporary self-signed certificate for $API_DOMAIN"
$COMPOSE run --rm --entrypoint sh certbot -c "
  mkdir -p '$LIVE' &&
  openssl req -x509 -nodes -newkey rsa:2048 -days 1 -subj '/CN=localhost' \
    -keyout '$LIVE/privkey.pem' -out '$LIVE/fullchain.pem'"

echo "2/4 starting the stack (nginx, API, worker, Postgres, Redis)"
$COMPOSE up -d --build proxy

echo "3/4 requesting the Let's Encrypt certificate"
$COMPOSE run --rm --entrypoint sh certbot -c "
  rm -rf '$LIVE' '/etc/letsencrypt/archive/$API_DOMAIN' '/etc/letsencrypt/renewal/$API_DOMAIN.conf'"
STAGING_ARG=""
[ "${STAGING:-0}" = "1" ] && STAGING_ARG="--staging"
$COMPOSE run --rm --entrypoint certbot certbot certonly --webroot -w /var/www/certbot \
  $STAGING_ARG -d "$API_DOMAIN" --email "$LETSENCRYPT_EMAIL" --agree-tos --no-eff-email \
  --rsa-key-size 2048 --non-interactive

echo "4/4 reloading nginx and starting certificate renewal"
$COMPOSE exec proxy nginx -s reload
$COMPOSE up -d certbot
echo "Done: https://$API_DOMAIN/health"
