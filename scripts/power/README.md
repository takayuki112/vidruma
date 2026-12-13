# Power settings (Phase 0)

Goal: never sleep or hibernate on AC power, even with the lid closed, so long crawls survive. Battery behaviour unchanged.

Machine: Ubuntu 22.04, GNOME. Applied 2026-12-13.

## Values before the change

| Setting | Old value |
|---|---|
| `/etc/systemd/logind.conf` `HandleLidSwitchExternalPower` | unset (commented out; systemd default = `suspend`) |
| `/etc/systemd/logind.conf.d/` | directory did not exist |
| gsettings `sleep-inactive-ac-type` | `'nothing'` (already correct, not changed) |
| gsettings `sleep-inactive-ac-timeout` | `3600` (not changed) |
| gsettings `sleep-inactive-battery-type` | `'nothing'` (not changed) |
| gsettings `sleep-inactive-battery-timeout` | `1200` (not changed) |

## What changed

Only one thing: a drop-in file `/etc/systemd/logind.conf.d/reef-ml-lid.conf`:

```
[Login]
HandleLidSwitchExternalPower=ignore
```

The main `logind.conf` was not edited. The setting takes effect after a reboot
(restarting `systemd-logind` under GNOME can end the desktop session).

## Revert

```bash
./scripts/power/revert.sh
```

Then reboot.
