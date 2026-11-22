# Correspondence-anchored STA experiments

This directory is isolated from the frozen STA, Hybrid, and Progressive
implementations in the repository root.

The first candidate keeps STA's calibrated full/fixed head partition.  Only
heads assigned to the two smallest STA windows are routed online.  Their
four-tile current-time base is augmented with up to four local temporal
anchors selected from the previous two temporal tiles, and competes with the
existing height/width expansions at the same final block budget.
