"""
Beim Klicken in das Plotfenster wird eine Spirale mit 5 Windungen und gegebener Parameterform an die Stelle
gezeichnet, geklickt wird.
"""

import functools
import numpy as np
import matplotlib.pyplot as plt


def koordinaten (xpos, ypos, t0=5):
    """
    Hier wird die gegebene Parametergleichung erstmal definiert und berechnet und von
    Polar- in kartesischen Koordinaten umgerechnet und um xpos und ypos verschoben.
    """
    t = np.linspace(0.0 , t0, 1500)
    r = (1/2)**t
    phi = 2*np.pi*t

    x = r * np.cos(phi) + xpos
    y = r * np.sin(phi) + ypos
    return x, y 


def maus_click (event, ax):
    """
    Zeichne eine Spirale ausgehend vom Mausklick.
    """
    mode = event.canvas.toolbar.mode
    if event.button == 1 and event.inaxes and mode == '':
        xpos = event.xdata
        ypos = event.ydata
        x, y = koordinaten(xpos, ypos)

        ax.plot(x, y, ls='-', lw=1, c='r')
        event.canvas.draw()

def main():
    """Hauptprogramm"""
    print(__doc__)                              

    # Erstelle einen Plotbereich
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, autoscale_on=False)
    ax.axis((-5.0, 5.0, -5.0, 5.0))                  # Achsenabschnitte
    ax.set_xlabel("x")                               # Achsenbeschriftung x-Achse
    ax.set_ylabel("y")                               # Achsenbeschriftung y-Achse

    klick_funktion = functools.partial(maus_click,
                                       ax=ax)
    fig.canvas.mpl_connect('button_press_event', klick_funktion)
    plt.show()

if __name__ == "__main__":
    main()