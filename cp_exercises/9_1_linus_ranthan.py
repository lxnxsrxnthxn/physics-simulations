"""
Dieses Programm simuliert die Bewegung von Teilchen in einem Potential der
Form:
    V(x) = g(x) + h(x)
mit:
    g(x) = V0 * cos(2 * pi * x) + a * sin(4 * pi * x)
    h(x) = alpha * x 
Die Teilchen unterliegen einer periodischen (an/aus) und zufälligen Kraft, die
durch die Funktionen g(x, a) und h(x, alpha) beschrieben wird. Das Programm
zeigt die Entwicklung der Teilchenpositionen sowie den Mittelwert über die
Zeit.
"""

import numpy as np
import matplotlib.pyplot as plt
import functools


def g(x, a):
    """
    Berechnet die modifizierte Potentialfunktion 
    g(x) = cos(2 * pi * x) + a * sin(4 * pi * x).
    Parameter:
    x: Positionen, an denen das Potential berechnet werden soll.
    a: Der Parameter für den Sinusterm.
    return:
    (array): Potentialfunktion g(x).
    """
    return np.cos(2 * np.pi * x) + a * np.sin(4 * np.pi * x)


def h(x, alpha):
    """
    Berechnet den linearen Potentialterm h(x) = alpha * x.
    Parameter:
    x: Positionen, an denen das Potential berechnet werden soll.
    alpha: Der Parameter des linearen Potentials.
    return:
    (array): Die Werte des linearen Potentials h(x).
    """
    return alpha * x


def f(t, T_on, T_off):
    """
    Berechnet, ob der externe Einfluss des Potentials aktiv ist (An/Aus) 
    basierend auf den Perioden T_on und T_off.
    Parameter:
    t: Die aktuelle Zeit.
    T_on: Die Dauer, in der der Einfluss aktiv ist.
    T_off: Die Dauer, in der der Einfluss inaktiv ist.
    return:
    (bool): Gibt True zurück, wenn der externe Einfluss aktiv ist,
            andernfalls False.
    """
    period = T_on + T_off
    return (t % period) >= T_off


def potential_derivative_grid(V0, x, a):
    """
    Berechnet die Ableitung des Potentials bezüglich der Position x.
    Parameter:
    V0: Die Amplitude des Potentials.
    x: Positionen, an denen die Ableitung berechnet werden soll.
    a: Der Parameter für den Sinusterm im Potential.
    return:
    (array): Die Ableitung des Potentials an den Positionen x.
    """
    return V0 * (- 2 * np.pi * np.sin(2 * np.pi * x)
                 + 4 * np.pi * a * np.cos(4 * np.pi * x))


def simulate_step(x, t, dt, V0, D, a, alpha, T_on, T_off):
    """
    Simuliert einen Schritt der Bewegung des Systems unter dem Einfluss des
    modifizierten Potentials und eines Zufallsterms.
    Parameter:
    x: Aktuelle Positionen des Systems.
    t: Die aktuelle Zeit.
    dt: Zeitschritt für die Simulation.
    V0: Die Amplitude des Potentials.
    D: Die Störstärke des Systems.
    a: Der Parameter für den Sinusterm im Potential.
    alpha: Der Parameter für den linearen Term im Potential.
    T_on: Die Dauer des 'An'-Zustands.
    T_off: Die Dauer des 'Aus'-Zustands.
    return:
    (array): Die neuen Positionen des Systems nach einem Zeitschritt.
    """
    F_grid = f(t, T_on, T_off) * (-potential_derivative_grid(V0, x, a))
    F_tilt = -alpha
    force = F_grid + F_tilt
    noise = np.sqrt(2 * D * dt) * np.random.normal(size=x.shape)
    return x + force * dt + noise


def plot_potential_and_histogram(ax, x_vals, x, t, a, alpha, T_on, T_off, V0):
    """
    Zeichnet das Histogramm der Positionen und das Potential.
    Parameter:
    ax: Achse, auf der die Darstellung erfolgt.
    x_vals: Diskretisierte Werte für die Positionen.
    x: Aktuelle Positionen des Systems.
    t: Die aktuelle Zeit.
    a: Der Parameter für den Sinusterm im Potential.
    alpha: Der Parameter für den linearen Term im Potential.
    T_on: Die Dauer des 'An'-Zustands.
    T_off: Die Dauer des 'Aus'-Zustands.
    V0: Die Amplitude des Potentials.
    """
    V_unmod = (V0 * g(x_vals, a) + h(x_vals, alpha))
    V_mod = f(t, T_on, T_off) * (V0 * g(x_vals, a) + h(x_vals, alpha))

    ax.clear()

    bins = 150
    x_range = (-4, 4)
    counts, bin_edges, _ = ax.hist(x, bins=bins, range=x_range, density=True,
                                   color='lightblue')

    ax.plot(x_vals, V_unmod, 'b--', label='Unmodifiziertes Potential')
    ax.plot(x_vals, V_mod, 'r', label='Modifiziertes Potential')

    ax.set_xlim(x_range)
    ax.set_ylim(-1, 6)
    ax.set_title(
        f"t = {t:.3f}, Zustand: {'An' if f(t, T_on, T_off) else 'Aus'}")
    ax.set_xlabel('Position')
    ax.set_ylabel('p(x,t)')
    ax.legend()


def plot_mean_value(ax, times, means, on_off_flags):
    """
    Zeichnet die Zeitentwicklung des Mittelwerts der Position ⟨x(t)⟩, 
    unterteilt nach 'An' und 'Aus'-Zuständen.
    Parameter:
    ax: Achse, auf der die Darstellung erfolgt.
    times: Zeiteinstellungen für die Darstellung.
    means: Die berechneten Mittelwerte der Position ⟨x(t)⟩.
    on_off_flags: Liste, die den Zustand (An/Aus) für jede Zeit angibt.
    """
    ax.clear()
    on_times = np.array(times)[on_off_flags]
    on_means = np.array(means)[on_off_flags]
    off_times = np.array(times)[~np.array(on_off_flags)]
    off_means = np.array(means)[~np.array(on_off_flags)]

    ax.scatter(off_times, off_means, label='Aus', color='blue', s=8)
    ax.scatter(on_times, on_means, label='An', color='black', s=8)
    ax.set_title("Erwartungswert über Zeit der Position")
    ax.set_xlabel("Zeit")
    ax.set_ylabel("⟨x(t)⟩")
    ax.legend()

    ax.set_xlim(0, 5.1)
    ax.set_ylim(-0.01, 0.5)


def maus_click(event, fig, axes, R, times, dt, D, V0, a, alpha,
                             T_on, T_off):
    """
    Führt die Simulation der Bewegung des Systems durch und animiert die 
    Zeitentwicklung im Phasenraum (Histogramm und Mittelwert).
    Parameter:
    event: Das Mausklick-Event zur Startauslösung der Simulation.
    fig: Die Figure für die Darstellung.
    axes: Achsen für die Darstellung.
    R: Die Anzahl der Teilchen im System.
    times: Die Zeitschritte für die Simulation.
    dt: Der Zeitschritt der Simulation.
    D: Die Störstärke des Systems.
    V0: Die Amplitude des Potentials.
    a: Der Parameter für den Sinusterm im Potential.
    alpha: Der Parameter für den linearen Term im Potential.
    T_on: Die Dauer des 'An'-Zustands.
    T_off: Die Dauer des 'Aus'-Zustands.
    """
    for ax in axes:
        ax.clear()

    fig.suptitle(" Smoluchowski-Feynman-Ratschen-Modell")

    x_vals = np.linspace(-4, 4, 500)
    x = np.zeros(R)
    means = []
    on_off_flags = []

    for n, t in enumerate(times):

        for i in range(100):
            x = simulate_step(x, t, dt, V0, D, a, alpha, T_on, T_off)

        # Plot im ersten Subplot (Histogramm + Potential)
        plot_potential_and_histogram(axes[0], x_vals, x, t, a, alpha, T_on,
                                     T_off, V0)

        mean_val = np.mean(x)
        means.append(mean_val)

        # Plot des Mittelwerts im zweiten Subplot
        state = f(t, T_on, T_off)
        on_off_flags.append(state)
        plot_mean_value(axes[1], times[:n + 1], means, on_off_flags)

        fig.canvas.flush_events()
        fig.canvas.draw()


def main():
    """
    Hauptfunktion
    """
    print(__doc__)

    # Parameter
    R = 10000                  # Realisierungen
    D = 0.08                   # Diffusionskonstant
    V0 = -0.7                  # Potentialhöhe/Amplitude
    a = 0.2                    # Asymmetriefaktor
    alpha = 0.0                # Kippwinkel
    theta = 0.7                # "AN / AUS"
    T = 1.0                    # Zeit
    T_off = T / (1 + theta)    # Zeit AUS
    T_on = T - T_off           # Zeit AN
    S = 3000                   # S
    dt = 1 / S                 # eine Zeitschrittweite
    N_period = 2999            # Länge einer Periode
    N_steps = 5 * N_period     # Länge 5 Perioden
    times = np.arange(0, N_steps + 1, 100) * dt

    print('Asymmetriefaktor a =', a)
    print('Kippwinkel alpha =', alpha)

    # Erstellen der Subplots
    fig, axes = plt.subplots(2, 1, figsize=(8, 10),
                             constrained_layout=True)
    fig.suptitle("Klicke ins Fenster, um die Simulation zu starten")

    klick_funktion = functools.partial(
        maus_click,
        fig=fig, axes=axes,
        R=R, times=times, dt=dt,
        D=D, V0=V0, a=a, alpha=alpha,
        T_on=T_on, T_off=T_off
    )

    fig.canvas.mpl_connect("button_press_event", klick_funktion)
    plt.show()


if __name__ == "__main__":
    main()



"""
(a) Mikroskopisch betrachtet entsteht der beobachtete Effekt im zeitlichen
Verlauf des Mittelwerts ⟨x(t)⟩ durch die asymmetrische Wirkung des 
zeitabhängigen Potentials: Während der "An"-Phasen wird das Potential 
    V(x) = V0 * g(x, a) + h(x, alpha) 
aktiviert und übt eine gerichtete Kraft auf die Teilchen aus, die sich 
dadurch im Mittel bevorzugt in eine Richtung bewegen. In der "Aus"-Phase
erfolgt eine rein diffusive Ausbreitung. Die Asymmetrie des Potentials 
(gesteuert durch den Parameter a) führt daher zu einer Netto-Verschiebung 
des Mittelwerts über die Zeit.

(b) Zur Maximierung des Effekts (i) wählen wir theta = 1.2 und a = 0.4. Diese
Parameter erzeugen ein ausgeprägtes asymmetrisches Potential mit gut 
ausbalancierten An-/Aus-Zeiten, wodurch der gerichtete Transport maximiert 
wird. Zur Minimierung (ii) wählen wir theta = 0.2 und a = 0.0. In diesem Fall
ist das Potential symmetrisch, und die An-Phasen sind sehr kurz, was bedeutet, 
dass keine bevorzugte Richtung erzwungen wird und sich der Mittelwert rein 
diffus verhält.

(c) Für die Abgabeparameter (z.B. V0 = -0.7, a = 0.2, theta = 0.7) kann ein
Kippwinkel von alpha ≈ 0.5 den asymmetrischen Einfluss des Potentials
kompensieren. Der lineare Term alpha * x wirkt dabei entgegengesetzt zur 
Richtung des mittleren Teilchentransports und kann diesen je nach Stärke
aufheben.
"""