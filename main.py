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

x_A = motif_A.flatten()
x_C = motif_C.flatten()

y_target_A = np.array([1, 0])
y_target_C = np.array([0, 1])

# 3.2 Affichage
fig, axes = plt.subplots(1, 2, figsize=(6, 3))
axes[0].imshow(motif_A, cmap='Greys')
axes[0].set_title("Motif A (cible : [1, 0])")

axes[1].imshow(motif_C, cmap='Greys')
axes[1].set_title("Motif C (cible : [0, 1])")

plt.tight_layout()
plt.show()


# 3.3 Propagation (Equation 1)

THETA = 1.0

def heaviside(u):
    return np.where(u >= 0, 1, 0)

def propager(x, W, theta=THETA):
    potentiel = (W @ x) - theta
    return heaviside(potentiel)


# 3.4 Apprentissage (Equation 2)

MU = 0.1

def apprendre(x, y_target, W, mu=MU):
    y = propager(x, W)
    erreur = y_target - y
    W = W + mu * np.outer(erreur, x)
    return W, erreur


# 3.5 Apprentissage et courbe d'erreur

W = np.zeros((2, 25))
err_A_list, err_C_list, err_tot_list = [], [], []

for epoque in range(20):
    W, err_A = apprendre(x_A, y_target_A, W, MU)
    W, err_C = apprendre(x_C, y_target_C, W, MU)

    eA = np.sum(np.abs(err_A))
    eC = np.sum(np.abs(err_C))

    err_A_list.append(eA)
    err_C_list.append(eC)
    err_tot_list.append(eA + eC)

    if eA + eC == 0:
        break

print(f"Convergence en {epoque + 1} epoque(s)")
print("Sortie A :", propager(x_A, W), "| Sortie C :", propager(x_C, W))

plt.figure()
plt.plot(err_tot_list, marker='o', label="Erreur totale")
plt.plot(err_A_list, linestyle='--', label="Erreur A")
plt.plot(err_C_list, linestyle='--', label="Erreur C")
plt.title("Evolution de l'erreur pendant l'apprentissage")
plt.xlabel("Epoque")
plt.ylabel("Erreur")
plt.legend()
plt.grid(True)
plt.show()


# 3.6 Comparaison des deux methodes

# Methode 1 : A jusqu'a reussite, puis C jusqu'a reussite
W1 = np.zeros((2, 25))
err_m1 = []

for _ in range(50):
    W1, err_A = apprendre(x_A, y_target_A, W1, MU)
    err_glob = np.sum(np.abs(y_target_A - propager(x_A, W1))) + np.sum(np.abs(y_target_C - propager(x_C, W1)))
    err_m1.append(err_glob)
    if np.sum(np.abs(err_A)) == 0:
        break

for _ in range(50):
    W1, err_C = apprendre(x_C, y_target_C, W1, MU)
    err_glob = np.sum(np.abs(y_target_A - propager(x_A, W1))) + np.sum(np.abs(y_target_C - propager(x_C, W1)))
    err_m1.append(err_glob)
    if np.sum(np.abs(err_C)) == 0:
        break

# Methode 2 : Presentation alternee de A et C
W2 = np.zeros((2, 25))
err_m2 = []

for _ in range(50):
    W2, _ = apprendre(x_A, y_target_A, W2, MU)
    err_glob = np.sum(np.abs(y_target_A - propager(x_A, W2))) + np.sum(np.abs(y_target_C - propager(x_C, W2)))
    err_m2.append(err_glob)
    if err_glob == 0:
        break

    W2, _ = apprendre(x_C, y_target_C, W2, MU)
    err_glob = np.sum(np.abs(y_target_A - propager(x_A, W2))) + np.sum(np.abs(y_target_C - propager(x_C, W2)))
    err_m2.append(err_glob)
    if err_glob == 0:
        break

plt.figure()
plt.plot(err_m1, marker='o', label="Methode 1 : A puis C")
plt.plot(err_m2, marker='s', label="Methode 2 : Alternee")
plt.title("Comparaison des methodes d'apprentissage")
plt.xlabel("Nombre de presentations")
plt.ylabel("Erreur globale (A + C)")
plt.legend()
plt.grid(True)
plt.show()


# 3.7 Generalisation sur entrees bruitees

def bruiter(x, p):
    x_bruit = x.copy()
    for j in range(len(x)):
        if np.random.rand() < p:
            x_bruit[j] = 1 - x_bruit[j]
    return x_bruit

valeurs_p = np.linspace(0, 1, 11)
nb_essais = 500
perf_A, perf_C, perf_tot = [], [], []

for p in valeurs_p:
    ok_A, ok_C = 0, 0
    for _ in range(nb_essais):
        if np.array_equal(propager(bruiter(x_A, p), W), y_target_A):
            ok_A += 1
        if np.array_equal(propager(bruiter(x_C, p), W), y_target_C):
            ok_C += 1
    perf_A.append(ok_A / nb_essais * 100)
    perf_C.append(ok_C / nb_essais * 100)
    perf_tot.append((ok_A + ok_C) / (2 * nb_essais) * 100)

plt.figure()
plt.plot(valeurs_p, perf_tot, color='black', marker='o', label="Performance globale")
plt.plot(valeurs_p, perf_A, linestyle='--', label="Reconnaissance A")
plt.plot(valeurs_p, perf_C, linestyle='--', label="Reconnaissance C")
plt.title("Taux de reconnaissance en fonction du bruit p")
plt.xlabel("Probabilite de bruit p")
plt.ylabel("Reussite (%)")
plt.legend()
plt.grid(True)
plt.show()


# 4. Affichage des poids et tests geometriques

fig, axes = plt.subplots(1, 2, figsize=(7, 3))
im0 = axes[0].imshow(W[0].reshape(5, 5), cmap='coolwarm')
axes[0].set_title("Poids neurone A")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(W[1].reshape(5, 5), cmap='coolwarm')
axes[1].set_title("Poids neurone C")
plt.colorbar(im1, ax=axes[1])
plt.tight_layout()
plt.show()

# Test translation et rotation
motif_A_decale = np.roll(motif_A, 1, axis=1)
motif_A_decale[:, 0] = 0
print("A normal :", propager(x_A, W))
print("A decale :", propager(motif_A_decale.flatten(), W))
print("A tourne :", propager(np.rot90(motif_A).flatten(), W))
