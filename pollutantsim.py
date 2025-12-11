import numpy
import matplotlib.pyplot as plt

F = 10.0
V = 2100.0
cP = 0.02
cO = 1.263
cD = 0.00001

P1_eq = 0.00377823
P2_eq = 0.001949116
P3_eq = 0.0008779942
O1_eq = 0.1085
O2_eq = 0.223436
O3_eq = 0.290468

def spike(t):
    return 0.01 if 50 < t < 100 else 0.0055

def run(P1_eq, P2_eq, P3_eq,O1_eq, O2_eq, O3_eq,t_final=200, dt=0.1):
    t = numpy.arange(0, t_final + dt, dt)

    P1 = numpy.zeros_like(t)
    P2 = numpy.zeros_like(t)
    P3 = numpy.zeros_like(t)
    O1 = numpy.zeros_like(t)
    O2 = numpy.zeros_like(t)
    O3 = numpy.zeros_like(t)

    P1[0] = P1_eq
    P2[0] = P2_eq
    P3[0] = P3_eq
    O1[0] = O1_eq
    O2[0] = O2_eq
    O3[0] = O3_eq

    for i in range(1, len(t)):
        Pin = spike(t[i - 1])

        dP1 = (F / V) * Pin - cP * P1[i - 1] * O1[i - 1] - (F / V) * P1[i - 1]
        dO1 = cO * P1[i - 1] * O1[i - 1] - cD * O1[i - 1] - (F / V) * O1[i - 1]
        P1[i] = max(P1[i - 1] + dP1 * dt, 0)
        O1[i] = max(O1[i - 1] + dO1 * dt, 0)

        dP2 = (F / V) * P1[i - 1] - cP * P2[i - 1] * O2[i - 1] - (F / V) * P2[i - 1]
        dO2 = (F / V) * O1[i - 1] + cO * P2[i - 1] * O2[i - 1] - cD * O2[i - 1] - (F / V) * O2[i - 1]
        P2[i] = max(P2[i - 1] + dP2 * dt, 0)
        O2[i] = max(O2[i - 1] + dO2 * dt, 0)

        dP3 = (F / V) * P2[i - 1] - cP * P3[i - 1] * O3[i - 1] - (F / V) * P3[i - 1]
        dO3 = (F / V) * O2[i - 1] + cO * P3[i - 1] * O3[i - 1] - cD * O3[i - 1] - (F / V) * O3[i - 1]
        P3[i] = max(P3[i - 1] + dP3 * dt, 0)
        O3[i] = max(O3[i - 1] + dO3 * dt, 0)

    return t, P1, P2, P3, O1, O2, O3

t, P1, P2, P3, O1, O2, O3 = run(P1_eq, P2_eq, P3_eq,O1_eq, O2_eq, O3_eq,t_final=1000, dt=0.1)

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(t, P1, 'b-', linewidth=1.5, label='Tank 1 Pollutant Concentration')
plt.plot(t, P2, 'r-', linewidth=1.5, label='Tank 2 Pollutant Concentration')
plt.plot(t, P3, 'g-', linewidth=1.5, label='Tank 3 Pollutant Concentration')
plt.plot(t, 0.52 * P3, 'm-', linewidth=1.5, label='Pollutant Concentration Outflow')
P_outflow = 0.52 * P3
max_outflow = P_outflow.max()
max_outflow_time = t[P_outflow.argmax()]
plt.plot(max_outflow_time, max_outflow, 'mo', markersize=4)
plt.text(max_outflow_time, max_outflow, f' Max: {max_outflow:.5f} g/m³', verticalalignment='bottom', horizontalalignment='left', color='m', fontsize=10)
plt.axhline(y=0.0005, color='k', linestyle='--', alpha=0.7, linewidth=1, label='Pollutant Concentration Outflow Limit')
plt.axvspan(50, 100, color='orange', alpha=0.2, label='Pollutant Inflow Increase')
plt.xlabel('t (h)')
plt.ylabel('P (g/m³)')
plt.title('Pollutant Concentration Over Time')
plt.grid(True, alpha=0.3)
plt.legend(fontsize=8)
plt.ylim(0.0, 0.005)
plt.yticks([0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.0030, 0.0035, 0.004, 0.0045, 0.005])
plt.xlim(0, 1000)
plt.xticks(numpy.arange(0, 1001, 50))
plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.4f'))
plt.grid(True, which='both', alpha=0.2)
plt.tight_layout()
plt.show()