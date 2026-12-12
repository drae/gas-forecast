# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Paul Owen
"""Gas forecast: forecasts the house's gas use from the weather and scores its own forecasts."""
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_track_time_change
from homeassistant.helpers.start import async_at_started

from .coordinator import GasForecastCoordinator

PLATFORMS = [Platform.SENSOR]

type GasForecastConfigEntry = ConfigEntry[GasForecastCoordinator]


async def async_setup_entry(hass: HomeAssistant, entry: GasForecastConfigEntry) -> bool:
    coordinator = GasForecastCoordinator(hass, entry)
    await coordinator.async_load()
    entry.runtime_data = coordinator
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_reload))

    # The first refit reads the season's statistics and history: run it once Home Assistant has started (the weather
    # entity is ready by then) rather than holding up startup; sensors are unavailable until it lands.
    @callback
    def _first(_hass: HomeAssistant) -> None:
        entry.async_create_task(hass, coordinator.async_refresh(), 'gas_forecast first refresh')

    entry.async_on_unload(async_at_started(hass, _first))

    # A new day: refit once the recorder has compiled yesterday's last hour, so today's sensors don't carry
    # yesterday's figures until the next hourly refresh.
    @callback
    def _new_day(_now) -> None:
        entry.async_create_task(hass, coordinator.async_refresh(), 'gas_forecast new day')

    entry.async_on_unload(async_track_time_change(hass, _new_day, hour=0, minute=2, second=0))
    return True


async def _reload(hass: HomeAssistant, entry: GasForecastConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: GasForecastConfigEntry) -> bool:
    if unloaded := await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        await entry.runtime_data.async_shutdown_tracking()
    return unloaded
