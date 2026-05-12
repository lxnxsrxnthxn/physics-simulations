"""
Es geht um eine gegebene Standardabbildung, wobei die Dynamik eines
gekickten Rotors im Phasenraum an Stelle eines Mausklicks mit gegebenem
K-Faktor abgebildet wird.
"""

import functools
import numpy as np
import matplotlib.pyplot as plt


def berechnung (theta0, p0, k, n_iter):
    """
    Zuerst wird ein Array mit "0" gefüllt, danach wird die
    Iterationsvorschrift wie in der Aufgabenstellung berechnet.
    """
    theta = np.zeros(n_iter)
    p = np.zeros(n_iter)
    theta[0], p[0] = theta0, p0

    # Schleife bis n für die Iteration.
    for n in range(1, n_iter):
        theta[n] = (theta[n - 1] + p[n-1]) % (2 * np.pi)
        p[n] = p[n-1] + k*np.sin(theta[n])
        p[n] = (p[n] + np.pi) % (2*np.pi) - np.pi

    return theta, p


def maus_click(event, ax, k, n_iter):
    """
    Iteriert bei Links-Klick 1000 Punkte ausgehend von der Mausposition.
    Bei Rechts-Klick wird die Iteration davor um 1000 Punkte in derselben
    Farbe fortgeführt.
    """
    # Prüfe, ob das Ereignis innerhalb der Ziel-Achse 'ax' stattgefunden hat.
    # "hasattr" Prüft, ob ein Objekt ein bestimmtes Attribut hat.
    # Ich brauchte es, da es sonst manchmal zu einem Attributfehler kam
    # Quelle zu "hasattr":
    # https://docs.python.org/3.11/library/functions.html#hasattr
    if (not hasattr(event, 'inaxes') or event.inaxes is None
            or event.inaxes != ax):
        return

    # Test, ob linke Maus-Taste und ob Zoomfunktion deaktiviert ist.
    mode = event.canvas.toolbar.mode
    if event.button == 1 and mode == '':
        theta0 = event.xdata
        p0 = event.ydata
        theta, p = berechnung(theta0, p0, k, n_iter)
        ax.plot(theta, p, '.', markersize=0.5)
        event.canvas.draw()

    # Test, on rechte Maustaste und ob schon eine Iteration mit Links-Klick
    # vorher passiert ist.
    elif event.button == 3 and ax.lines:
        last_x = ax.lines[-1].get_xdata()[-1]    # Letzter x-Wert von davor
        last_y = ax.lines[-1].get_ydata()[-1]    # Letzter y-Wert von davor
        theta_ext, p_ext = berechnung(last_x, last_y, k, n_iter)
        ax.plot(theta_ext, p_ext, '.', markersize=0.3,
                color=ax.lines[-1].get_color())
        event.canvas.draw()


def main ():
    """
    Hauptprogramm
    """
    print(__doc__)                               # Ausgabe Programm Doc-String
    k_var = 2.4
    n_iter_var = 1000

    # Erstelle einen Plotbereich
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, autoscale_on=False)
    ax.axis((0, 2*np.pi, -np.pi, np.pi))                # Achsenabschnitte
    ax.set_xlabel(r'$\theta$')                          # x-Achse
    ax.set_ylabel(r'$p$')                               # y-Achse

    klick_funktion = functools.partial(
        maus_click,
        ax=ax,
        k=k_var,
        n_iter=n_iter_var
    )

    fig.canvas.mpl_connect('button_press_event', klick_funktion)
    plt.show()

if __name__ == "__main__":
    main()



"""
Beobachtungen zur Phasenraumstruktur:

K = 0:   Vollständig integrabel, ausschließlich geschlossene, reguläre Orbits.
K = 0.3: Erste Störungen der regulären Bahnen, beginnende chaotische Regionen.
K = 1.0: Koexistenz stabiler Inseln und ausgedehnter chaotischer Bereiche.
K = 2.4: Dominanz chaotischer Dynamik, jedoch noch stabilitätsnahe 
         Inselstrukturen.
K = 6.0: Weitgehend chaotischer Phasenraum, nur wenige reguläre Zonen bleiben
         erhalten.
K = 6.7: Nahezu vollständige chaotische Durchmischung des Raums.

Besonders bei intermediären Werten (z.B. K = 2.4) zeigen sich in den
Übergangsbereichen zwischen regulären und chaotischen Zonen 'komplexe, 
hierarchisch organisierte' Strukturen.
"""

