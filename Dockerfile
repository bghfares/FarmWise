# Utiliser une image de base avec Conda
FROM continuumio/miniconda3  

# Définir le répertoire de travail
WORKDIR /app  

# Copier le fichier des dépendances
COPY environment.yml .  

# Installer les dépendances avec Conda
RUN conda env create -f environment.yml && conda clean --all -y  

# Activer l'environnement par défaut
SHELL ["conda", "run", "-n", "tensorflow_env", "/bin/bash", "-c"]  

# Copier le code de ton projet
COPY . .  

# Exposer le port 5000
EXPOSE 5000

# Définir la commande par défaut
CMD ["python", "-m", "src.visualization.dashboard"]
