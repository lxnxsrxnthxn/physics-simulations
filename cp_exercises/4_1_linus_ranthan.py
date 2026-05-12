"""
Doppelmuldenpotential Simulation.
Simuliert die Bewegung eines Teilchens im Doppelmuldenpotential und zeigt die
Trajektorien im Phasenraum sowie eine stroboskopische Darstellung.
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import functools
from typing import Tuple, Union


def potential(x: Union[float, np.ndarray], t: float, A: float,
              B: float, omega: float) -> Union[float, np.ndarray]:
    """
    Berechnet das Doppelmuldenpotential V(x,t).
    Parameter:
    x: Position des Teilchens.
    t: Zeitpunkt.
    A, B, omega: Parameter des Potentials.
    Returns:
    Wert des Potentials an (x, t).
    """
    return x**4 - x**2 + x * (A + B * np.sin(omega * t))


def potential_derivative(x: Union[float, np.ndarray], t: float, A: float,
                         B: float, omega: float) -> Union[float, np.ndarray]:
    """
    Berechnet die Ableitung des Potentials V'(x,t) nach x.
    Parameter:
    x: Position des Teilchens.
    t: Zeitpunkt.
    A, B, omega: Parameter des Potentials.
    Returns:
    Ableitung des Potentials.
    """
    return 4 * x**3 - 2 * x + A + B * np.sin(omega * t)


def hamilton_eqs(z: Tuple[float, float], t: float, A: float, B: float,
                 omega: float) -> Tuple[float, float]:
    """
    Berechnet die Hamiltonschen Gleichungen.
    Parameter:
    z: Tuple aus Position x und Impuls p.
    t: Zeitpunkt.
    A, B, omega: Parameter des Potentials.
    Returns:
    Tuple der Ableitungen (dx/dt, dp/dt).
    """
    x, p = z       # speichert x und p zusammen in einem Tupel
    dxdt = p
    dpdt = -potential_derivative(x, t, A, B, omega)
    return dxdt, dpdt


def maus_click(event, ax_strob, ax_traj, A: float, B: float, omega: float,
               T: float, n_points: int) -> None:
    """
    Verarbeitet Mausklicks und zeigt die Trajektorien.
    Parameter:
    event: Mausklick-Ereignis.
    ax_strob, ax_traj: Achsenobjekte für die Darstellung.
    A, B, omega, T, n_points: Parameter für die Berechnung.
    """
    if not hasattr(event, 'inaxes') or event.inaxes not in [ax_strob, ax_traj]:
        return
    if event.canvas.toolbar.mode != '':
        return

    x0, p0 = event.xdata, event.ydata
    z0 = (x0, p0)

    # Zeitpunkte für Integration
    t_strobe = np.arange(0, n_points * T, T)
    t_end = t_strobe[-1]
    t_continuous = np.linspace(0, t_end, n_points * 20)

    # Numerische Lösung
    sol_cont = odeint(hamilton_eqs, z0, t_continuous, args=(A, B, omega))
    sol_strobe = odeint(hamilton_eqs, z0, t_strobe, args=(A, B, omega))

    ax_traj.plot(sol_cont[:, 0], sol_cont[:, 1], '-', linewidth=0.7)
    ax_strob.plot(sol_strobe[:, 0], sol_strobe[:, 1], '.', markersize=1)

    event.canvas.draw()
    ax_traj.figure.canvas.draw()
    ax_strob.figure.canvas.draw()


def zeichne_potential(ax, A: float, B: float, omega: float) -> None:
    """
    Zeichnet das Potential im Phasenraum.
    Parameter:
    ax: Achsenobjekt.
    A, B, omega: Parameter des Potentials.
    """
    x = np.linspace(-2, 2, 400)
    p = np.linspace(-2, 2, 400)
    X, P = np.meshgrid(x, p)
    V = potential(X, 0, A, B, omega)
    H = 0.5 * P ** 2 + V
    ax.contour(X, P, H, levels=12, colors='gray', linewidths=0.7)


def plot()-> Tuple[plt.Figure, plt.Axes, plt.Axes]:
    """
    Erstellt die Plotbereiche für die Trajektorien und stroboskopische
    Darstellung.
    Returns:
    Tuple mit der Figur und den Achsenobjekten.
    """
    fig = plt.figure(figsize=(8, 10))
    ax_traj = fig.add_subplot(2, 1, 1, autoscale_on=False)
    ax_strob = fig.add_subplot(2, 1, 2, autoscale_on=False)

    ax_traj.axis((-2, 2, -2, 2))
    ax_traj.set_xlabel(r'$x$')
    ax_traj.set_ylabel(r'$p$')
    ax_traj.set_title("Trajektorie (x,p)")

    ax_strob.axis((-2, 2, -2, 2))
    ax_strob.set_xlabel(r'$x$')
    ax_strob.set_ylabel(r'$p$')
    ax_strob.set_title("stroboskopische Darstellung (x,p)")

    return fig, ax_traj, ax_strob


def main() -> None:
    """
    Hauptprogramm
    """
    print(__doc__)

    A: float = 0.25
    B: float = 0.1
    omega: float = 1.0
    T: float = 2 * np.pi / omega
    n_points: int = 250

    print('A =', A)
    print('B =', B)
    print('omega =', omega)

    # Erstelle einen Plotbereich
    fig, ax_traj, ax_strob = plot()

    zeichne_potential(ax_traj, A, B, omega)
    zeichne_potential(ax_strob, A, B, omega)

    klick_funktion = functools.partial(
        maus_click,
        ax_strob=ax_strob,
        ax_traj=ax_traj,
        A=A,
        B=B,
        omega=omega,
        T=T,
        n_points=n_points
    )

    fig.canvas.mpl_connect('button_press_event', klick_funktion)
    plt.show()

if __name__ == "__main__":
    main()

"""
Ich war die letzten male nicht ganz zufrieden mit meinen Punkten, daher habe
ich mich mit Kommilitonen von mir mal darüber unterhalten was ich die nächten 
male besser machen kann. Da wurde mir empfohlen unter anderem meine Funktionen
besser und übersichtlicher zu beschriften (ähnlich wie ich es jetzt gemacht
habe). Dazu wollte ich wissen wie man Stilpunkte bekommen kann und einer von
meinen Freunden, welche CP schon letztes Jahr belegt hat meinte, zum einen, 
das was man "typing" nennt, also habe ich mir mühe gegeben das auch 
anzupassen. Ich hoffe das passt soweit und sieht dieses mal besser aus.
https://docs.python.org/3/library/typing.html 
"""

"""
a) – Fall ohne Antrieb (B = 0):
Für B = 0 ist das System konservativ, da das Potential V(x) = x^4 - x^2 + A*x
zeitunabhängig ist. Es enthält zwei stabile Minima (linke und rechte Mulde)
und ein instabiles Maximum dazwischen. Im Phasenraum erscheinen:
 - Geschlossene Bahnen um die Minima -> entsprechen periodischen Oszillationen.
 - Für größere Energien: Trajektorien, die beide Minima umschließen -> 
   Rotation.

b) – Fall mit Antrieb (B = 0.1):
Durch den zeitabhängigen Anteil im Potential
V(x, t) = x^4 - x^2 + x*(A + B*sin(ωt)) ist das System nicht mehr konservativ.
Die Energie ändert sich im Verlauf der Zeit. Im Phasenraum beobachtet man 
nun deutlich komplexeres Verhalten:
 - Es treten quasiperiodische und chaotische Bahnen auf.
 - Einige Trajektorien bleiben nahe geschlossener Kurven -> quasiperiodisch.
 - Andere füllen größere Bereiche -> chaotisches Verhalten.
Besonders auffällig ist im stroboskopischen Phasenraum die Entstehung
von Inselstrukturen (um periodische Bahnen) und diffuse Punktewolken,
was ein Hinweis auf chaotische Dynamik ist.

c) - Beispiel für periodische Trajektorie:
- Bei Startwerten z.B. x0 = -1.086, p0 = 0.000 ergibt sich eine periodische
  Trajektorie.
- Diese bildet im stroboskopischen Plot einen geschlossenen Punkt.
- Periode: T = 2π/ω ≈ 6.283 s  (da Stroboskop-Zeitabstände genau T sind, 
  entspricht ein Punkt einer vollen Periode)
"""

