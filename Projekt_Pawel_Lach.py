import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, BaggingClassifier, StackingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
import joblib

# Dodatkowe importy dla ładnego wyświetlania w Google Colab
from IPython.display import display, HTML, Markdown

def main():
    display(Markdown("## PROJEKT ZALICZENIOWY: Komitety Klasyfikatorów - Sztuczna Inteligencja"))
    
    # =====================================================================
    # 1. POBIERANIE I EKSPLORACJA DANYCH
    # =====================================================================
    # Cel: Wczytanie danych z repozytorium UCI, wstępna analiza i wizualizacja
    # =====================================================================
    print("\n[1/5] Pobieranie pełnego zbioru danych MAGIC Gamma Telescope...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data"
    columns = ['fLength', 'fWidth', 'fSize', 'fConc', 'fConc1', 'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist', 'class']
    
    df = pd.read_csv(url, names=columns)
    
    # Wyświetlanie podstawowych informacji o zbiorze (dla ładnego efektu w Colab)
    display(Markdown("### Podsumowanie zbioru danych:"))
    summary_df = pd.DataFrame({
        'Typ danych': df.dtypes,
        'Brakujące wartości': df.isnull().sum()
    })
    display(summary_df)
    print(f"Liczebność klas:\n{df['class'].value_counts().to_string()}")

    # --- DODANY WYKRES ROZRZUTU (SCATTER PLOT) ZGODNY ZE ZDJĘCIEM ---
    # Tworzymy wykres przed mapowaniem klas na 0/1, aby zachować oryginalne etykiety 'g' i 'h'
    plt.figure(figsize=(10, 6))
    # Używamy alpha=0.5 do przezroczystości punktów i usuwamy obramowania punktów (edgecolor)
    sns.scatterplot(data=df, x='fLength', y='fWidth', hue='class', 
                    alpha=0.5, edgecolor=None, palette={'g': '#7FB3D5', 'h': '#F8C471'})
    plt.title('Wykres rozrzutu dla dwóch pierwszych cech (fLength vs fWidth)', fontsize=14)
    plt.xlabel('fLength')
    plt.ylabel('fWidth')
    plt.legend(title='class')
    plt.tight_layout()
    plt.show() # Wyświetla wykres bezpośrednio w komórce Colab
    # ----------------------------------------------------------------

    # Przygotowanie danych do uczenia - zamiana klas tekstowych na binarne (1 i 0)
    # g = gamma (sygnał), h = hadron (tło)
    X = df.drop(columns=['class']).values
    y = df['class'].map({'g': 1, 'h': 0}).values

    # Podział na zbiór treningowy (80%) i testowy (20%)
    # stratify=y zapewnia, że proporcja klas 'g' i 'h' będzie taka sama w obu zbiorach
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    display(Markdown(f"**Dane podzielone!** Treningowe: `{X_train.shape[0]}` rekordów, Testowe: `{X_test.shape[0]}` rekordów."))

    # =====================================================================
    # 2. OPTYMALIZACJA MODELI BAZOWYCH (KROSOWALIDACJA)
    # =====================================================================
    # Cel: Znalezienie najlepszych hiperparametrów dla pojedynczych modeli.
    # Używamy Pipeline, aby StandardScaler uczył się tylko na foldach treningowych.
    # =====================================================================
    print("\n[2/5] Optymalizacja modeli bazowych (kNN, DT, NN)...")
    
    # StratifiedKFold dzieli zbiór treningowy na 5 części (foldów) zachowując proporcje klas
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Definicja modeli i siatek hiperparametrów do przetestowania
    models_config = {
        'kNN': { # k-Najbliższych Sąsiadów
            'model': Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier(weights='distance'))]),
            'grid': {'clf__n_neighbors': [5, 7, 9, 11]} # Testujemy różną liczbę sąsiadów
        },
        'DT': { # Drzewo Decyzyjne
            'model': Pipeline([('scaler', StandardScaler()), ('clf', DecisionTreeClassifier(random_state=42))]),
            'grid': {'clf__max_depth': [5, 10, 15, None], 'clf__min_samples_leaf': [1, 2, 4]} # Głębokość drzewa i liście
        },
        'NN': { # Sieć Neuronowa (Wielowarstwowy Perceptron)
            'model': Pipeline([('scaler', StandardScaler()), ('clf', MLPClassifier(max_iter=400, early_stopping=True, random_state=42))]),
            'grid': {'clf__hidden_layer_sizes': [(50,), (100,), (50, 25)], 'clf__alpha': [0.0001, 0.001]} # Architektura sieci i regularyzacja
        }
    }

    best_base_models = {}
    params_results = []
    
    # Pętla przeszukująca (GridSearch) dla każdego modelu
    for name, config in models_config.items():
        print(f" -> Trwa przeszukiwanie siatki (GridSearch) dla {name}...")
        # scoring='f1_macro' - optymalizujemy pod kątem balansu między precyzją a czułością dla obu klas
        gs = GridSearchCV(config['model'], config['grid'], cv=cv, scoring='f1_macro', n_jobs=-1)
        gs.fit(X_train, y_train)
        
        best_base_models[name] = gs.best_estimator_
        params_results.append({'Model': name, 'Najlepsze parametry': str(gs.best_params_), 'F1_CV': round(gs.best_score_, 4)})

    display(Markdown("### Wyniki strojenia modeli bazowych:"))
    display(pd.DataFrame(params_results))

    # =====================================================================
    # 3. BUDOWA KOMITETÓW KLASYFIKATORÓW (ENSEMBLES)
    # =====================================================================
    # Cel: Połączenie modeli w komitety, aby uzyskać lepszą skuteczność
    # niż każdy z modeli bazowych osobno.
    # =====================================================================
    print("\n[3/5] Budowa komitetów klasyfikatorów...")
    voting_estimators = [(name, model) for name, model in best_base_models.items()]

    # A) VOTING (Głosowanie)
    # Hard: Klasyfikacja wg większości głosów (np. 2 modele mówią '1', 1 mówi '0' -> wynik '1')
    voting_hard = VotingClassifier(estimators=voting_estimators, voting='hard')
    # Soft: Klasyfikacja na podstawie średniego prawdopodobieństwa ze wszystkich modeli
    voting_soft = VotingClassifier(estimators=voting_estimators, voting='soft')

    # B) BAGGING (Bootstrap Aggregating)
    # Wyciągamy wyuczone drzewo z najlepszego modelu DT (bez skalera, skaler dajemy do głównego Pipeline'u)
    dt_best_pure = best_base_models['DT'].named_steps['clf']
    
    # Bagging z domyślnym Drzewem Decyzyjnym (głębokim)
    bag_default = Pipeline([('scaler', StandardScaler()), ('clf', BaggingClassifier(estimator=DecisionTreeClassifier(random_state=42), n_estimators=100, n_jobs=-1, random_state=42))])
    # Bagging z zoptymalizowanym Drzewem Decyzyjnym (płytkim/ograniczonym)
    bag_best = Pipeline([('scaler', StandardScaler()), ('clf', BaggingClassifier(estimator=dt_best_pure, n_estimators=100, n_jobs=-1, random_state=42))])

    # C) STACKING
    # Model nadrzędny (final_estimator) uczy się na przewidywaniach modeli bazowych
    stack_lr = StackingClassifier(estimators=voting_estimators, final_estimator=LogisticRegression(max_iter=1000), cv=5, n_jobs=-1)
    stack_rf = StackingClassifier(estimators=voting_estimators, final_estimator=RandomForestClassifier(n_estimators=100, random_state=42), cv=5, n_jobs=-1)

    ensembles = {
        'Voting (Hard)': voting_hard,
        'Voting (Soft)': voting_soft,
        'Bagging (Domyślne DT)': bag_default,
        'Bagging (Optymalne DT)': bag_best,
        'Stacking (Regresja Logistyczna)': stack_lr,
        'Stacking (Las Losowy)': stack_rf
    }

    # =====================================================================
    # 4. EWALUACJA NA ZBIORZE TESTOWYM
    # =====================================================================
    # Cel: Sprawdzenie jak nauczone komitety radzą sobie na nowych, 
    # niewidzianych wcześniej danych.
    # =====================================================================
    print("\n[4/5] Uczenie komitetów i ewaluacja na zbiorze testowym...")
    results = []
    
    for name, model in ensembles.items():
        # Uczymy komitet na pełnym zbiorze treningowym
        model.fit(X_train, y_train)
        # Przewidujemy klasy dla zbioru testowego
        preds = model.predict(X_test)
        
        # Zapisujemy metryki oceny jakości klasyfikacji
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, preds),
            'F1-Macro': f1_score(y_test, preds, average='macro'),
            'Precision': precision_score(y_test, preds, average='macro', zero_division=0),
            'Recall': recall_score(y_test, preds, average='macro', zero_division=0)
        })

    # Sortowanie wyników od najlepszego F1-Macro
    df_results = pd.DataFrame(results).sort_values(by='F1-Macro', ascending=False)
    
    display(Markdown("### ROZSZERZONA TABELA WYNIKÓW (Zbiór testowy, 10 cech)"))
    # display(df.style...) pozwala na ładne pokolorowanie największych wartości w tabeli
    display(df_results.style.highlight_max(subset=['Accuracy', 'F1-Macro', 'Precision', 'Recall'], color='lightgreen', axis=0))

    # Wyciągnięcie i wyświetlenie pełnego raportu dla zwycięskiego modelu
    best_name = df_results.iloc[0]['Model']
    best_model = ensembles[best_name]
    
    print(f"\nSzczegółowy raport (Classification Report) dla zwycięzcy: {best_name}")
    print(classification_report(y_test, best_model.predict(X_test)))

    # =====================================================================
    # 5. GENEROWANIE WYKRESU WYNIKÓW I ZAPIS MODELU
    # =====================================================================
    # Cel: Zobrazowanie skuteczności poszczególnych komitetów na wykresie
    # słupkowym i utrwalenie najlepszego modelu na dysku.
    # =====================================================================
    print("\n[5/5] Generowanie wykresu Seaborn i zapisywanie modelu...")
    sns.set_theme(style="whitegrid", context="notebook")
    plt.figure(figsize=(14, 8))
    
    # Przekształcenie danych do formatu "long" dla biblioteki seaborn
    df_melted = df_results.melt(id_vars='Model', value_vars=['Accuracy', 'F1-Macro'], var_name='Metryka', value_name='Wynik')
    
    palette = sns.color_palette("Set2")
    ax = sns.barplot(x='Model', y='Wynik', hue='Metryka', data=df_melted, palette=palette, edgecolor=".2")
    
    # Dodawanie wartości liczbowych nad słupkami
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='center', xytext=(0, 8), textcoords='offset points', fontsize=10, fontweight='bold')
                    
    plt.title('Porównanie Komitetów Klasyfikatorów - Skuteczność', fontsize=16, fontweight='bold', pad=15)
    plt.ylabel('Wartość metryki', fontsize=12)
    plt.xlabel('Rodzaj Komitetu', fontsize=12)
    
    # Automatyczne dostosowanie osi Y, żeby lepiej było widać różnice
    min_val = df_melted['Wynik'].min()
    plt.ylim(min_val - 0.05, 1.0) 
    
    plt.xticks(rotation=30, ha='right')
    plt.legend(loc='upper right', bbox_to_anchor=(1, 1.1)) # Legenda lekko wyciągnięta do góry
    plt.tight_layout()
    
    plt.savefig('Wykres_Efektu_Zaliczenie.png', dpi=300)
    plt.show() # Wyświetla drugi wykres w Colabie
    
    # Zapis (serializacja) najlepszego modelu do pliku .pkl
    joblib.dump(best_model, 'Ostateczny_Komitet_Model.pkl')
    
    display(Markdown("---"))
    display(Markdown("**[ZAKOŃCZONO]** Wykres wyników zapisany jako `Wykres_Efektu_Zaliczenie.png`."))
    display(Markdown(f"**[ZAKOŃCZONO]** Najlepszy model (**{best_name}**) zserializowany do `Ostateczny_Komitet_Model.pkl` i gotowy do wdrożenia."))

if __name__ == '__main__':
    # Wywołanie głównej funkcji
    main()