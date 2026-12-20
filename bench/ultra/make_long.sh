#!/bin/bash
# Cut the 40-120 s public test clips into scratch/long.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p scratch/long
A=$HOME/Work/voxasr-research/data/ami; V=$HOME/Work/voxasr-research/data/voxconverse
c() { python3 -I bench/ultra/cut.py "$1" "scratch/long/$2.wav" "$3" "$4"; }
c $A/ES2004b.wav L1_ES2004b_200_40 200 240
c $A/EN2002b.wav L2_EN2002b_100_60 100 160
c $A/TS3003a.wav L3_TS3003a_300_90 300 390
c $A/IS1009a.wav L4_IS1009a_500_120 500 620
c $V/clfcg.wav L5_clfcg_200_45 200 245
c $V/cadba.wav L6_cadba_100_75 100 175
c $V/aepyx.wav L7_aepyx_60_50 60 110
c $V/dkabn.wav L8_dkabn_30_100 30 130
