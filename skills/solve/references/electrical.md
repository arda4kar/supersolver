# Electrical, electronics, energy and control

Column 2 names the type; run `describe` on it before writing the spec. Values may be written as 4.7k, 100n or 2meg; **M means mega, m milli**.

| The user says | Type | Note |
|---|---|---|
| Voltages, currents, gain, cut-off, switching behaviour | `circuit` | ideal op-amps have no saturation or bandwidth; for transistors use a SPICE program |
| Resistor or capacitor values I can buy | `component_values` | checks every combination and the tolerance |
| Filter from pass band, stop band, attenuation | `filter_design` | linear phase = FIR, larger delay |
| Frequencies in a measurement, harmonics, noise, vibration | `spectrum` | sample at more than twice the highest frequency |
| Power factor, compensation, cable voltage drop | `ac_power` | |
| Bus voltages, line loading, losses | `power_flow` | per unit; "no operating point" usually means overload |
| Which generators run, dispatch, reserve | `unit_commitment` | |
| Battery, solar, tariffs, peak shaving; size of a battery | `battery` | assumes that prices and load are known; re-plan as they change |
| PI or PID settings | `pid_tuning` | accepts a step test; Ms 1.4 cautious, 2.0 aggressive |
| Stability, margins, overshoot, state feedback | `control_analysis` | |
| Place parts or wires | `qap`, `graph_partition`, `spanning_tree` | |
| Logic function | `logic_minimize` | |
| Failure rate and lifetime of devices | `life_data`, `system_reliability` | |
| Any other design formula with an optimum | `blackbox` | bounds and constraints as expressions |

- Check the result at the corners: tolerance, temperature, minimum and maximum supply.
- Protection, earthing and cable sizes follow the local standard (for example IEC 60364). The engine calculates; it does not certify.
- An energy project is also an investment: feed the yearly saving into `cash_flow`.
