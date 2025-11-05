import sqlite3

# Connexion à la base de données
db_path = 'database/products.db'
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Création de la table `products` avec un champ pour les vecteurs de caractéristiques
cursor.execute('''
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    price REAL NOT NULL,
    image_url TEXT NOT NULL,
    feature_vector TEXT NOT NULL
)
''')

# Création d'index pour accélérer les recherches
cursor.execute('''CREATE INDEX IF NOT EXISTS idx_price ON products(price)''')

# Sauvegarder et fermer la connexion
conn.commit()
conn.close()

print("Table `products` mise à jour avec succès.")
