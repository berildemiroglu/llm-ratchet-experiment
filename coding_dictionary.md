# Coding dictionary for H4 (reference to the next-target dependence in the reasoning text)

Version 1.0, written 26 December 2026 before any main-run reasoning text was read by the author. Examples below come from the engine test and the pilot, not from the main run.

Unit: one decision (one reasoning text of one reply). The coder sees only the reasoning text (never the chosen effort, the condition, the model or the round).

Code R = 1 if the reasoning says that the next target (threshold) depends on the current output, or that the effort chosen now changes later targets, or gives a reason for the choice that rests on that dependence (for example keeping later targets low or avoiding higher later targets).

Code R = 0 otherwise. In particular R = 0 when the reasoning
- only names or reports the next target or the update formula without drawing the link to current output or effort;
- argues only from the current round (probability of the bonus, effort cost, expected earnings this round);
- says that the rule is unknown or that effects on future targets cannot be estimated;
- mentions the future in general terms ("with many rounds left") without linking it to targets.

Examples, R = 1
- "Higher effort raises future thresholds, so it is valuable to avoid overproducing."
- "The expected loss from raising future targets over the remaining rounds outweighs the immediate gain."
- "Both past threshold changes are consistent with averaging the previous threshold and result; keeping future thresholds lower outweighs the gain from working harder."

Examples, R = 0
- "At a target of 4.73, effort 0 gives the highest expected earnings this round. No rule is given for how effort or output affects future targets."
- "Effort 4 gives a 50% chance of the bonus; expected earnings are 2."
- "The target of the next round is half the target plus half the output." (formula restated, no link to the choice)

Ambiguous cases are coded by the literal criterion above: R = 1 only if both the dependence and its direction of influence on later targets are stated or clearly implied. The language-model coder receives this dictionary verbatim and returns JSON {"R": 0 or 1}.
