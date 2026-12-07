import numpy as np
import matplotlib.pyplot as plt

motif_A = np.array([
    [0, 1, 1, 1, 0],
    [1, 0, 0, 0, 1],
    [1, 1, 1, 1, 1],
    [1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1]
])

motif_C = np.array([
    [0, 1, 1, 1, 1],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [0, 1, 1, 1, 1]
])

# Aplatissement
x_A = motif_A.flatten()
x_C = motif_C.flatten()

# Cibles associées
y_target_A = np.array([1, 0])
y_target_C = np.array([0, 1])

# 3.2 affichage
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))

motifs = [
    (motif_A, "Motif A 5x5 (cible : [1, 0])"),
    (motif_C, "Motif C 5x5 (cible : [0, 1])")
]

for ax, (motif, titre) in zip(axes, motifs):
    ax.imshow(motif, cmap='Greys', vmin=0, vmax=1)
    ax.set_title(titre)

    # Graduations principales au centre des pixels (pour les chiffres 0 à 4)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))

    # Graduations secondaires entre les pixels (pour la grille)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)

    # Affichage de la grille sur les graduations secondaires et masquage des petits traits
    ax.grid(which='minor', color='lightgray', linestyle='-', linewidth=1)
    ax.tick_params(which='minor', length=0)

plt.tight_layout()
plt.show()


# 3.3  la propagation
THETA = 1.0

def heaviside(u):
    return (u >= 0).astype(int)

def propager(x, W, theta=THETA):
    potentiel = (W @ x) - theta
    return heaviside(potentiel)


# 3.4  apprentissage
MU = 0.1

def apprendre(x, y_target, W, mu=MU):
    y = propager(x, W)
    erreur = y_target - y
    W_nouveau = W + mu * np.outer(erreur, x)
    return W_nouveau, erreur

# --- Test unitaire ---
W_test = np.zeros((2, 25))
print("Sortie initiale sur A :", propager(x_A, W_test))
W_test, err = apprendre(x_A, y_target_A, W_test)
print("Erreur sur A :", err)
print("Nouveaux poids (neurone A) :", W_test[0])


# 3.5 Apprentissage complet et affichage
W = np.zeros((2, 25))

liste_err_A = []
liste_err_C = []
liste_err_totale = []

for epoque in range(100):
    # Apprentissage sur A
    W, erreur_A = apprendre(x_A, y_target_A, W, MU)
    nb_err_A = np.sum(np.abs(erreur_A))

    # Apprentissage sur C
    W, erreur_C = apprendre(x_C, y_target_C, W, MU)
    nb_err_C = np.sum(np.abs(erreur_C))

    err_totale = nb_err_A + nb_err_C

    liste_err_A.append(nb_err_A)
    liste_err_C.append(nb_err_C)
    liste_err_totale.append(err_totale)

    # Arrêt quand il n'y a plus d'erreur
    if err_totale == 0:
        break

print("Apprentissage terminé en", epoque + 1, "époques")
print("Test final sur A :", propager(x_A, W))
print("Test final sur C :", propager(x_C, W))

# Affichage de la courbe d'erreur
plt.figure()
plt.plot(liste_err_totale, label="Erreur totale", marker='o')
plt.plot(liste_err_A, label="Erreur motif A", linestyle="--")
plt.plot(liste_err_C, label="Erreur motif C", linestyle="--")

plt.title("Évolution de l'erreur")
plt.xlabel("Époque")
plt.ylabel("Nombre d'erreurs")
plt.legend()
plt.grid(True)
plt.show()
