#pragma once

/*
 * ember_player_validate.h — Internal song-layout validation for ember_player_eir.c.
 *
 * Verifies EIR header geometry, ring-buffer capacities, output/scope/PDAT/gm.dls
 * windows against EMBER_PROG_TOP before allocating player resources (ADR 0006, ADR 0009).
 */

#include "ember_reader.h"
#include <stdbool.h>

bool eir_player_validate_song(const Ember_Song* song);
