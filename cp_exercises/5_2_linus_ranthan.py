"""
Das programm simuliert gekoppelte Kipppunkte und plottet diese. Hinzu kommt
eine Anpassung, wenn man Maßnahmen einführt, welche dem Kippen entgegenwirkt.
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint


def coupled_tipping_rhs(x, t, T_limits, taus, d, delta_GMT, S):
    """
    Berechnet die rechte Seite des Differentialgleichungssystems für
    gekoppelte Kipppunkte.
    Parameter:
    x: Zustandsvektor der Kipppunkte
    t: Zeitvariable (nicht genutzt, aber notwendig für odeint)
    T_limits: Kipptemperaturen der Kipppunkte
    taus: charakteristische Zeitskalen der Kipppunkte
    d: Stärke der Kopplung zwischen den Kipppunkten
    delta_GMT: Änderung der globalen Mitteltemperatur
    S: Kopplungsmatrix
    Rückgabe:
    dxdt: Änderungsrate des Zustandsvektors
    """
    interaction = np.dot(S, x + 1)  # Lineare Kopplung der Zustände
    dxdt = (-x**3 + x + np.sqrt(4 / 27) * delta_GMT / T_limits +
            d * interaction / 10) / taus
    return dxdt


def simulate_coupled_system(x0_vec, T_limits, taus, d, delta_GMT, S, t_max,
                            t_steps):
    """
    Führt die zeitliche Integration des Systems der gekoppelten Kipppunkte
    durch.
    Parameter:
    x0_vec: Anfangszustände der Kipppunkte
    T_limits, taus, d, delta_GMT, S: wie oben
    t_max: maximale Simulationszeit
    t_steps: Anzahl der Zeitschritte
    Rückgabe:
    t: Zeitvektor
    sol: Lösungsmatrix der Zustände über die Zeit
    """
    t = np.linspace(0, t_max, t_steps)
    sol = odeint(coupled_tipping_rhs, x0_vec, t, args=(T_limits, taus, d,
                                                       delta_GMT, S))
    return t, sol


def plot(axs):
    """
    Bereitet das Layout des Plots vor: Achsenbeschriftung, Titel, Gitter,
    Linien.
    Parameter:
    axs: matplotlib-Achse
    """
    axs.set_xlabel("Zeit")
    axs.set_ylabel("Zustand")
    axs.set_title("Einfluss von Klimaschutzmaßnahmen auf gekoppelte"
                  " Kipppunkte")
    axs.grid(True)
    axs.legend(loc="upper left", fontsize=9, frameon=True)
    axs.axhline(1 / np.sqrt(3), linestyle='--', color='black', linewidth=0.8)
    axs.axhline(-1 / np.sqrt(3), linestyle='--', color='black', linewidth=0.8)
    plt.tight_layout()
    plt.show()


def plot_scenario(axs, t, x, style, label, colors, kipppunkt_labels, i=0):
    """
    Plottet den Zeitverlauf eines Szenarios für alle Kipppunkte rekursiv.
    Parameter:
    axs: matplotlib-Achse
    t: Zeitvektor
    x: Lösungsmatrix (Zustände der Kipppunkte über die Zeit)
    style: Linienstil für das Szenario
    label: Bezeichnung des Szenarios
    colors: Farbvektor je Kipppunkt
    kipppunkt_labels: Namen der Kipppunkte
    i: aktueller Kipppunktindex (für rekursiven Aufruf)
    """
    if not isinstance(x, np.ndarray) or x.ndim != 2:
        print(f"[Fehler] Ungültige Lösung: {x}")
        return
    if i >= x.shape[1]:
        return

    axs.plot(t, x[:, i], linestyle=style, color=colors[i],
             label=f"{label} – {kipppunkt_labels[i]}" if i == 0 else None)

    plot_scenario(axs, t, x, style, label, colors, kipppunkt_labels, i + 1)


def run_scenarios(scenarios, idx, axs, x0_vec, T_limits, taus, d, delta_GMT_0,
                  alpha_aff, alpha_ene, alpha_car, S, tau_max, t_steps,
                  colors, kipppunkt_labels):
    """
    Führt die Simulation und das Plotten für alle gegebenen Szenarien rekursiv
    durch.
    Parameter:
    scenarios: Liste von Szenarien mit Reduktionswerten und Plotstilen
    idx: aktueller Szenario-Index
    axs: matplotlib-Achse
    x0_vec, T_limits, taus, d, delta_GMT_0, S: Modellparameter
    alpha_aff, alpha_ene, alpha_car: Reduktionsfaktoren für Einflussbereiche
    tau_max: maximale Simulationsdauer
    t_steps: Anzahl Zeitschritte
    colors: Farbvektor für Kipppunkte
    kipppunkt_labels: Beschriftung der Kipppunkte
    """
    if idx >= len(scenarios):
        return

    s = scenarios[idx]
    # Berechnung der Temperaturänderung durch Klimaschutzmaßnahmen
    delta_GMT = delta_GMT_0 - (
        alpha_aff * s["aff"] / 100 +
        alpha_ene * s["ene"] / 100 +
        alpha_car * s["car"] / 100
    )

    # Simulation
    result = simulate_coupled_system(x0_vec, T_limits, taus, d, delta_GMT, S,
                                     tau_max, t_steps)

    if not isinstance(result, tuple) or len(result) != 2:
        print(f"[FEHLER] Ungültige Rückgabe von simulate_coupled_system:"
              f" {result}")
        return

    t, x = result

    if not isinstance(x, np.ndarray) or x.ndim != 2:
        print(f"[FEHLER] x ist ungültig: Typ {type(x)}, Inhalt {x}")
        return

    # Plot
    plot_scenario(axs, t, x, s["style"], s["label"], colors, kipppunkt_labels)

    # Rekursiver Aufruf für das nächste Szenario
    run_scenarios(scenarios, idx + 1, axs, x0_vec, T_limits, taus, d,
                  delta_GMT_0, alpha_aff, alpha_ene, alpha_car,
                  S, tau_max, t_steps, colors, kipppunkt_labels)


def main():
    """
    Hauptfunktion
    """
    print(__doc__)

    # Kipppunktparameter
    T_limits = np.array([1.6, 5.0, 5.5, 3.8])   # Kipptemperaturen
    taus = np.array([4900, 2400, 300, 50])      # Zeitskalen
    S = np.array([                              # Kopplungsmatrix
        [0.0, 1.3, -5.7, 0.0],
        [7.7, 0.0, 1.2, 0.0],
        [6.4, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0]
    ])
    x0_vec = -np.ones(4)                     # Anfangszustände
    d = 0.16                                 # Kopplungsstärke

    # Reduktionsfaktoren durch Maßnahmen
    alpha_aff = 0.2                          # Reduktionsfaktor Aufforstung
    alpha_ene = 0.3                          # Reduktionsfaktor Energie
    alpha_car = 0.1                          # Reduktionsfaktor Verkehr
    delta_GMT_0 = 2.0                        # Erwärmung

    tau_max = 20 * np.max(taus)
    t_steps = 1000

    # Szenarien: verschiedene Maßnahmenstufen
    scenarios = [
        {"label": "Keine Maßnahmen", "aff": 0, "ene": 0, "car": 0,
         "style": "-"},
        {"label": "Moderate Maßnahmen", "aff": 40, "ene": 50, "car": 50,
         "style": "--"},
        {"label": "Starke Maßnahmen", "aff": 80, "ene": 80, "car": 80,
         "style": ":"}
    ]

    kipppunkt_labels = ['GIS', 'WAIS', 'AMOC', 'AR']  # Labels
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']  # Farben

    # Plotbereich
    fig, axs = plt.subplots(1, 1, figsize=(10, 6))

    # Szenarien simulieren und darstellen
    run_scenarios(scenarios, 0, axs, x0_vec, T_limits, taus, d,
                  delta_GMT_0, alpha_aff, alpha_ene, alpha_car,
                  S, tau_max, t_steps, colors, kipppunkt_labels)

    # Plotformatierung
    plot(axs)


if __name__ == "__main__":
    main()


"""
Idee war es sich die gleichen gekoppelten Kipppunkte wie aus der 5.1 sich
herzunehmen aber den deltaGMT Wert anzupassen. Man kann der Erwärmung durch
verschiedene Faktoren, welche man anpasst verbessern. Ich habe mir hier
überlegt das ganze durch Aufforstung, Klimaneutrale Energiegewinnung und
Verkehr zu erreichen. Dabei habe ich mir die Gleichung:
deltaGMT_real = deltaGMT - np.sum( alpha_i * Maßnahme)
die Daten sind dabei nur hypothetisch und könnten durch reelle ersetzt
werden, die alpha_i sind die Reduktionsfaktoren und die Maßnahme was der 
jeweilige Teil in Prozent für Auswirkungen hat.
Geplotet werden nun die gleichen Plots wie in 5.1 C, aber dazu auch jeweils 
der Plot mit gewissen Auswirkungen, zb stark (80%)
"""
