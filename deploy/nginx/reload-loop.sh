#!/bin/sh
# Runs from the nginx image's entrypoint hooks: reload nginx every 12 hours in the background so
# certificates renewed by the certbot container are picked up without a restart.
(while :; do sleep 43200; nginx -s reload; done) &
