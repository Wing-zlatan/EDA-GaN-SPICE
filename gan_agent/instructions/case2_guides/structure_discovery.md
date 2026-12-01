# RF structure discovery from measured evidence

Start with the task's intrinsic card and its declared circuit. When frequency or
bias trends need a structural explanation, inspect the saved evidence or call
gan_query with kind="structure". Core fitting, further diagnosis and a structural
test are choices driven by the current evidence; no structure action is required
before the first fit. The reference-only diagnostic does not depend on the card,
but a poor core can dominate reference-minus-prediction residuals.

## Method origin

The Agent proposed testing series inductance during an earlier Case2 run. The
team adopted that idea as reusable GaN calibration experience. The `all_three`
policy defines Lg/Ld/Ls as the candidate network for this task. The current
Agent uses the data to choose when to test it, then uses same-core comparisons
and full-task evidence to retain, revise or withdraw the extension. Trial scales
and fitted inductance values come from current data and numerical fitting.

## Read the evidence

- Check the reference impedance, actual frequency in Hz, port order, device geometry,
  bias and model flags. An excluded or ill-conditioned S-to-Z conversion weakens the
  evidence. Use all four complex S parameters; an S11-only input impedance does not
  replace the two-port matrix.
- For each matrix component, compare Im(Z)=A/omega with Im(Z)=A/omega+omega*L.
  Coefficients are fitted on normalized frequency. The highest-frequency quarter is
  held out when comparing prediction errors. A positive fitted coefficient alone
  is insufficient: examine held-out improvement, remaining error and frequency span.
- Compare like devices and protocols across distinct biases. A persistent positive
  omega contribution with similar scale is compatible with external series
  inductance. Strong bias dependence, inconsistent signs, poor held-out prediction,
  or a capacitive-only fit already at numerical precision weakens that explanation.
  Also consider intrinsic charge, access impedance, non-quasistatic behavior and
  measurement/de-embedding assumptions. Compare the full matrix summaries as well as
  approximate branches. The all-bias comparison is retained alongside every fixed
  drain-bias regime, since gain and nonreciprocity change with drain bias. Inspect
  contrary regimes and gate-bias exceptions; do not discard them to make a fit agree.
  A matrix diagonal coefficient is an effective port trend, not an extracted Lg/Ld.
- Read reference-minus-prediction separately. Its sign is explicit: a positive
  contribution is missing from the prediction. A poor intrinsic card can dominate
  this residual, so agreement between reference and residual trends matters more
  than the residual alone. Disagreement is evidence to investigate, not permission
  to force a topology.

For gate/drain ports, the approximate branch clues use the symmetric off-diagonal
coefficient for Ls, the gate diagonal minus that coefficient for Lg, and the drain
diagonal minus it for Ld. An ideal three-terminal shared-source series network has
this form. The actual ASM instance has a fourth bulk terminal at the task's
specified external connection: inserting a source inductor does not move bulk to
the internal source. Intrinsic nonreciprocity and that bulk connection prevent
treating these estimates as an exact circuit extraction. Report them as tentative
scales with their frequency/bias limitations. The diagnostic does not provide a
validated parameter card. The task's declared inductance policy binds the gate,
drain and source branches into one complete network when current evidence supports
an inductive extension. This jointly represents the terminals' coupled series
effects; it does not assert that each branch has been independently identified.
The initial card remains intrinsic; the extension is tested against its actual responses.

A failed same-core test constrains the tested parent and element combination.
Revisit it only when updated core responses, cross-bias consistency or another
specific observation supplies new evidence. Testing one terminal does not exclude
all possible structures. Repeating an unchanged failed trial adds no evidence.

## Propose a falsifiable test

Use gan_structure with an explicit parent_card, evidence, reason, expected and
refutation. The evidence should name the relevant views, frequency range, fit
comparison and bias consistency; explain any contrary clues.

Choose the action from those observations:

- decision="retain_core": the current topology remains the working hypothesis
  when the available evidence does not justify an external element.
- decision="test_series_inductance": test the complete Lg/Ld/Ls network. The
  diagnostic's `three_port_template` is available only when at least one real
  held-out frequency comparison supports the inductive explanation. Use its
  current-data scales or supply an explicitly justified positive `inductances_H`
  mapping. The host completes omitted ports from the same parent and diagnostic,
  and reports the completed values and their evidence. All three are subsequently
  adjustable as the bound network. An inconclusive isolated branch estimate is
  retained as counterevidence rather than converted into a structural omission.
- decision="test_pure": test removal of an existing series extension when that
  ablation addresses the current hypothesis.

The structure tool compares actual subcircuits using the same intrinsic parent
parameters and the task's views. Do not optimize intrinsic parameters between the
two sides of this comparison. Algebraically adding j*omega*L to Z is useful for
forming a hypothesis, but it does not verify the four-terminal ASM netlist.

The template preserves counterevidence. An identifiable positive branch uses its
supported current coefficient. An unresolved port receives a weak positive scale
from the observed supported inductance and the measured minimum/maximum frequency
ratio; it is explicitly labeled `unresolved_requires_joint_test`. This is an
observable trial scale, not an extracted true value or proof of that port. Evaluate
the real complete network, then jointly fit Lg, Ld and Ls with relevant intrinsic
parameters when the residual supports coupling. The tiny isolated source estimate
can be biased by the external bulk terminal and nonreciprocity. Its inconclusive
sign does not outweigh a same-core actual-circuit ablation.

Inspect the resulting paired full-task score and domain/view differences, including
DC and CV preservation, all RF components, and any convergence failure. Record
whether the predicted pattern changed and whether the proposed refutation occurred.
A test candidate becoming the current working card is not a scientific acceptance
decision. After feedback, explicitly choose the parent for the next action. Retain,
revise or reject the structural hypothesis from that evidence, and keep the formal
task objective and final acceptance procedure unchanged.
