#pragma once

// ember_player_validate.h — Internal song-layout validation for ember_player_eir.c.
//
// Verifies EIR header geometry, ring-buffer capacities, output/scope/PDAT/gm.dls
// windows against EMBER_PROG_TOP before allocating player resources.

#include "ember_song_internal.h"
#include <stdbool.h>

bool ember_player_validate_song(const EmSong* song);
