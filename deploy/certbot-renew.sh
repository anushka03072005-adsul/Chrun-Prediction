#!/bin/sh
# certbot container loop: try to renew twice a day (certbot only renews when close to expiry).
trap exit TERM
while :; do
    certbot renew --webroot -w /var/www/certbot --quiet
    sleep 12h &
    wait $!
done
