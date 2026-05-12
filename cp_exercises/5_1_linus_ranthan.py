"""
Das Programm simuliert und visualisiert das Verhalten einzelner und
gekoppelter Kipppunkte in Klimasystemen und zeigt, wie sich ihr Zustand über
die Zeit und in Abhaengigkeit eines Steuerparameters veraendert.
"""

import numpy as np
import matplotlib.pyplot as plt
import functools
from scipy.integrate import odeint

def single_tipping_point_rhs(x, t, c):
    """
    Rechte Seite der Differentialgleichung für ein einzelnes Kipppunkt-System.
    Parameter:
    x: aktueller Zustand
    t: Zeit (nicht genutzt, aber nötig für odeint)
    c: Systemparameter
    Returns:
    dx/dt: Änderungsrate von x
    """
    return -x**3 + x + c


def simulate_final_states(c_values, x0, t_max, t_steps):
    """
    Simuliert die Endzustände eines Kipppunkt-Systems für verschiedene
    Parameterwerte c.
    Parameter:
    c_values: Liste von c-Werten
    x0: Anfangswert von x
    t_max: maximale Simulationszeit
    t_steps: Anzahl Zeitschritte
    Returns:
    Endwerte von x für jedes c
    """
    t = np.linspace(0, t_max, t_steps)
    x = x0 * np.ones(len(c_values))
    final_values = odeint(single_tipping_point_rhs, x, t, args=(c_values,))
    return final_values[-1,:]


def simulate_trajectory(c, x0, t_max, t_steps):
    """
    Simuliert die Trajektorie x(t) für ein gegebenes c.
    Parameter:
    c: Systemparameter
    x0: Anfangswert
    t_max: maximale Simulationszeit
    t_steps: Anzahl Zeitschritte
    Returns:
    t: Zeitachse
    x: Zustandswerte über die Zeit
    """
    t = np.linspace(0, t_max, t_steps)
    sol = odeint(single_tipping_point_rhs, x0, t, args=(c,))
    sol = np.array(sol)
    if sol.ndim == 1:
        x = sol
    else:
        x = sol[:, 0]
    return t, x


def coupled_tipping_rhs(x, t, T_limits, taus, d, delta_GMT, S):
    """
    Rechte Seite des Differentialgleichungssystems für gekoppelte Kipppunkte.
    Parameter:
    x: Zustandsvektor aller Kipppunkte
    t: Zeit
    T_limits: Kipp-Schwellenwerte
    taus: Zeitskala
    d: Wechselwirkungsstärke
    delta_GMT: Erwärmung
    S: Kopplungsmatrix
    Returns:
    dx/dt: Änderungsraten der Kipppunkte
    """
    interaction = np.dot(S, x + 1)
    dxdt = ( -x**3 + x + np.sqrt(4 / 27) * delta_GMT / T_limits + d *
             interaction / 10 ) / taus
    return dxdt


def simulate_coupled_system(x0_vec, T_limits, taus, d, delta_GMT, S, t_max, t_steps):
    """
    Simuliert das gekoppelte Kipppunkt-System über die Zeit.
    Parameter:
    x0_vec: Anfangszustände aller Kipppunkte
    T_limits: Kipp-Schwellen
    taus: Zeitskala
    d: Wechselwirkungsstärke
    delta_GMT: Erwärmung
    S: Kopplungsmatrix
    t_max: maximale Simulationszeit
    t_steps: Anzahl Zeitschritte
    Returns:
    t: Zeitachse
    sol: Zeitverlauf aller Kipppunkte
    """
    t = np.linspace(0, t_max, t_steps)
    sol = odeint(coupled_tipping_rhs, x0_vec, t, args=(T_limits, taus, d, delta_GMT, S))
    return t, sol


def maus_click(event, ax_finals, ax_traj, t_max, t_steps, x_limit):
    """
    Callback-Funktion für Mausklicks im Plot. Zeigt die Trajektorie für
    gewählten Startpunkt.
    Parameter:
    event: Klick-Ereignis
    ax_finals: Achse für die Finalwerte
    ax_traj: Achse für die Trajektorie
    t_max: maximale Simulationszeit
    t_steps: Anzahl Zeitschritte
    x_limit: Schwellenwert zur Farbgebung
    """
    if not hasattr(event, 'inaxes') or event.inaxes != ax_finals:
        return
    if event.canvas.toolbar.mode != '':
        return

    c = event.xdata
    x0 = event.ydata

    ax_finals.plot(c, x0, 'o', markersize=4, color='orange')
    t, x = simulate_trajectory(c, x0, t_max, t_steps)
    x_final = x[-1]

    if x_final < -x_limit:
        color = 'blue'
    elif x_final > x_limit:
        color = 'red'
    else:
        color = 'gray'

    ax_traj.plot(t, x, color=color, linewidth=1)
    ax_finals.figure.canvas.draw()
    ax_traj.figure.canvas.draw()


def plot_final_values(ax, c_vals_neg, final_neg, c_vals_pos, final_pos):
    """
    Zeichnet die Endwerte x(t->∞) gegen den Parameter c.
    Parameter:
    ax: Achse für den Plot
    c_vals_neg: c-Werte mit negativem x0
    final_neg: Endwerte bei negativem Start
    c_vals_pos: c-Werte mit positivem x0
    final_pos: Endwerte bei positivem Start
    """
    ax.plot(c_vals_neg, final_neg, color='green')
    ax.plot(c_vals_pos, final_pos, color='green')
    ax.set_title(r"$x(t\rightarrow\infty)$ as function of parameter c")
    ax.set_xlabel("c")
    ax.set_ylabel(r"$x(t\rightarrow\infty)$")


def configure_trajectory_plot(ax, t_max, x_limit):
    """
    Konfiguriert das Layout für den Trajektorienplot.
    Parameter:
    ax: Achse
    t_max: maximale Zeit
    x_limit: Schwellenwert für Kipppunkte
    """
    ax.set_title("Trajektorie x(t) für gewählten Punkt")
    ax.set_xlabel("t")
    ax.set_ylabel("x(t)")
    ax.set_xlim(0, t_max)
    ax.set_ylim(-2, 2)
    ax.axhline(x_limit, linestyle='--', color='black', linewidth=0.8)
    ax.axhline(-x_limit, linestyle='--', color='black', linewidth=0.8)


def plot_coupled_tipping_points(ax, t_c, x_c, x_limit):
    """
    Zeichnet den Zeitverlauf mehrerer gekoppelter Kipppunkte.
    Parameter:
    ax: Achse für den Plot
    t_c: Zeitachse
    x_c: Kipppunktverläufe (n x 4)
    """
    labels = ["GIS", "WAIS", "AMOC", "AR"]
    for i in range(4):
        ax.plot(t_c, x_c[:, i], label=labels[i])
    ax.set_title(r'Gekoppelte Kipppunkte $x_i(t)$')
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'$x_i(t)$')
    ax.legend()
    ax.axhline(x_limit, linestyle='--', color='black', linewidth=0.8)
    ax.axhline(-x_limit, linestyle='--', color='black', linewidth=0.8)


def main():
    """
    Hauptprogramm
    """
    print(__doc__)

    # Parameter für Einzel-Systeme
    t_max = 100                       # maximale Zeit
    t_steps = 1000                    # Zeitschritte
    x_limit = 1 / np.sqrt(3)          # x_limit
    sqrt_4_27 = np.sqrt(4 / 27)       # intervallgrenze

    # c-Werte für zwei Richtungen
    c_vals_neg = np.linspace(-1.5, sqrt_4_27, 300)
    c_vals_pos = np.linspace(-sqrt_4_27, 1.5, 300)

    # Endwerte simulieren
    final_neg = simulate_final_states(c_vals_neg, -1, t_max, t_steps)
    final_pos = simulate_final_states(c_vals_pos, 1, t_max, t_steps)

    # Plot-Struktur
    fig, axes = plt.subplot_mosaic("""AB
                                      CC""", figsize=(10, 8))
    ax_finals = axes["A"]
    ax_traj = axes["B"]

    # Einzel-Systeme
    plot_final_values(ax_finals, c_vals_neg, final_neg, c_vals_pos, final_pos)
    configure_trajectory_plot(ax_traj, t_max, x_limit)

    # Parameter für gekoppeltes System
    T_limits = np.array([1.6, 5.0, 5.5, 3.8])  # GIS, WAIS, AMOC, AR
    taus = np.array([4900, 2400, 300, 50])
    S = np.array([
        [0.0, 1.3, -5.7, 0.0],
        [7.7, 0.0, 1.2, 0.0],
        [6.4, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0]
    ])
    x0_vec = -np.ones(4)
    d = 0.16
    delta_GMT = 1.8
    tau_max = 20 * np.max(taus)
    t_steps_c = 2000

    # Gekoppelte Kipppunkte simulieren
    t_c, x_c = simulate_coupled_system(x0_vec, T_limits, taus, d, delta_GMT, S, tau_max, t_steps_c)
    plot_coupled_tipping_points(axes["C"], t_c, x_c, x_limit)

    # Interaktive Mausfunktion aktivieren
    klick_funktion = functools.partial(
        maus_click,
        ax_finals=ax_finals,
        ax_traj=ax_traj,
        t_max=t_max,
        t_steps=t_steps,
        x_limit=x_limit
    )
    fig.canvas.mpl_connect('button_press_event', klick_funktion)

    plt.show()


if __name__ == "__main__":
    main()



"""
(a) Verhalten der Kurven im zweiten Plotbereich und Bedeutung der Kurven im 
ersten:
Der zweite Plotbereich ("Trajektorie x(t) für gewählten Punkt") zeigt, wie
sich der Zustand x(t) über die Zeit entwickelt, abhängig von der Startposition
x0 und dem Parameter c. Dabei ist zu beobachten:
- Für kleine |c| oszilliert x(t) oft um eine stabile Gleichgewichtslage 
  (nahe 0).
- Wenn c groß genug positiv ist, strebt das System gegen einen stabilen
  positiven Zustand (x -> +1). Umgekehrt bei stark negativem c gegen x -> -1.
- Der Anfangswert x0 entscheidet mit, zu welchem Gleichgewicht das System
  kippt, vor allem in der Nähe des kritischen Bereichs (zwischen −sqrt(4/27) ≈ 
  −0.385 und +sqrt(4/27) ≈ +0.385), wo mehrere stabile Zustände existieren.
Der erste Plotbereich visualisiert die stabilen Endzustände in Abhängigkeit vom
Parameter c. Für c < −0.385 und c > +0.385 gibt es jeweils nur einen 
stabilen Zustand, dazwischen existieren drei Gleichgewichte – zwei stabile 
(oben und unten) und ein instabiler in der Mitte.

(b) Verhalten bei langsamem Ändern von c von −1 -> +1 -> 0:
Beginnt man bei c = −1 und einem Zustand x ≈ −1, bleibt das System in diesem
Zustand, bis c den kritischen Wert von +sqrt(4/27) überschreitet – erst dann
kippt es plötzlich nach oben (x -> +1). Wenn man c anschließend langsam 
wieder auf 0 zurückführt, bleibt das System trotzdem im positiven Zustand.
Der Pfad beim Erhöhen von c unterscheidet sich vom Pfad beim Absenken. 
Diese Eigenschaft ist für Kipppunkte typisch und bedeutet, dass Rückkehr zu
alten Bedingungen nicht automatisch den alten Zustand wiederherstellt.

(c) Gekoppelter Fall – Einfluss der Parameter und Kipp-Reihenfolge:
Die gekoppelten Gleichungen modellieren vier Kippelemente: GIS, WAIS, AMOC, AR.
Die Parameter, die die Kipp-Reihenfolge beeinflussen, sind:
- T_limits: Temperatur-Schwellenwerte. Je niedriger T_limit[i], desto früher
  kippt Element i bei wachsendem delta_GMT.
- taus: Reaktionszeiten. Ein kleines tau bedeutet, dass das Element schneller
  auf Veränderungen reagiert.
- d: Wechselwirkungsstärke. Ein höheres d verstärkt die gegenseitigen 
  Einflüsse.
- S: Kopplungsmatrix. Die Werte S[i,j] geben an, wie stark Element j auf i 
  wirkt.
Beispielhafte Interpretation der Kopplungsmatrix:
- GIS wird stark von WAIS (1.3) und negativ von AMOC (−5.7) beeinflusst.
- WAIS wird besonders stark durch GIS (7.7) und leicht durch AMOC (1.2) 
  beeinflusst.
- AMOC wird durch GIS (6.4) beeinflusst, wirkt aber auf kein anderes Element.
Daraus ergibt sich:
- AMOC hat keine ausgehende Wirkung, aber ist stark von anderen abhängig – ein
  passives Element.
- GIS und WAIS beeinflussen sich gegenseitig stark – sie können sich also
  gegenseitig ins Kippen ziehen.
- Die Reihenfolge des Kippens hängt von T_limits, tau und den Kopplungen ab.
  Bei typischen Werten kippen zuerst GIS oder WAIS (niedrige Schwelle), 
  was durch ihre starken Kopplungen die übrigen Elemente mitziehen kann.

Fazit: Das Modell verdeutlicht, wie sensible Kipppunkte nicht nur durch
globale Erwärmung (delta_GMT), sondern auch durch Rückkopplungen untereinander
destabilisiert werden können – ein zentraler Aspekt in der Klimaforschung.
"""
