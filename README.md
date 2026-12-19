Perceptron - Reconnaissance de motifs (Lettres A et C)

Implémentation simple d'un Perceptron monocouche en Python (avec NumPy et Matplotlib) pour apprendre à reconnaître les lettres A et C sur une grille binaire de 5x5 pixels.


Contenu du projet

• Propagation et apprentissage : Fonction d'activation de Heaviside et mise à jour des poids.
• Comparaison des méthodes : Test entre l'apprentissage séquentiel (A puis C) et l'apprentissage alterné (A et C en boucle).
• Généralisation au bruit : Évaluation du taux de reconnaissance lorsque les pixels sont inversés aléatoirement avec une probabilité p.
• Visualisation : Affichage des grilles d'entrée 5x5, des courbes d'erreur et des matrices de poids appris (« fantômes » de A et C).

Installation et exécution

Installer les bibliothèques nécessaires puis lancer le script :
bash
pip install numpy matplotlib
python main.py
Utilisez le code avec précaution.