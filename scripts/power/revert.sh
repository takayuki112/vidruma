#!/usr/bin/env bash
# Revert Phase 0 power changes. See README.md in this folder for the old values.
set -euo pipefail

echo "Removing logind drop-in (needs sudo)..."
sudo rm -f /etc/systemd/logind.conf.d/reef-ml-lid.conf
sudo rmdir --ignore-fail-on-non-empty /etc/systemd/logind.conf.d 2>/dev/null || true

# GNOME settings were not changed, but restore the recorded values to be safe.
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing'
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-timeout 3600
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-battery-type 'nothing'
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-battery-timeout 1200

echo "Done. Reboot for the lid behaviour to return to default (suspend on lid close)."
