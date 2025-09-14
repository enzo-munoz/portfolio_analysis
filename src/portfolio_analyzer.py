import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

class PortfolioAnalyzer:
    """
    Classe principale pour l'analyse complète de portefeuille.
    Implémente les métriques de risque, l'optimisation, et la génération de rapports.
    """
    
    def __init__(self, returns_data, weights=None, risk_free_rate=0.02):
        """
        Initialise l'analyseur de portefeuille.
        
        Arguments justifiés:
        - returns_data: DataFrame des rendements historiques (obligatoire pour tout calcul)
        - weights: Poids optionnels (si None, égaux par défaut - approche conservatrice)
        - risk_free_rate: Taux sans risque pour Sharpe ratio (2% par défaut, proche des taux actuels)
        """

        self.returns_data = returns_data
        print(type(self.returns_data))
        self.assets = returns_data.columns.tolist()
        print(f"Assets: {self.assets}")
        self.num_assets = len(self.assets)
        
        # Poids égaux si non spécifiés (diversification maximale par défaut)
        if weights is None:
            self.weights = np.array([1.0 / self.num_assets] * self.num_assets)
        else:
            self.weights = np.array(weights)
            # Vérification critique : somme = 100%
            if not np.isclose(self.weights.sum(), 1.0):
                raise ValueError(f"Somme des poids = {self.weights.sum():.4f}, doit être 1.0")
        
        self.risk_free_rate = risk_free_rate
        
        # Cache pour éviter les recalculs (optimisation performance)
        self._correlation_matrix = None
        self._covariance_matrix = None
        self._portfolio_returns = None

    def get_portfolio_returns(self):
        """
        Calcule les rendements historiques du portefeuille.
        
        Justification: Les rendements pondérés sont la base de toute analyse de portefeuille.
        Formula: R_portfolio = Σ(weight_i × return_i)
        """
        if self._portfolio_returns is None:
            self._portfolio_returns = (self.returns_data * self.weights).sum(axis=1)
        return self._portfolio_returns
    
    def calculate_correlation(self):
        """
        Calcule la matrice de corrélation entre les actifs.
        
        Justification: 
        - La corrélation mesure la diversification (corrélation faible = meilleure diversification)
        - Essentielle pour comprendre comment les actifs bougent ensemble
        - Base pour l'optimisation de Markowitz
        """
        if self._correlation_matrix is None:
            self._correlation_matrix = self.returns_data.corr()
        return self._correlation_matrix
    
    def calculate_covariance_matrix(self):
        """
        Calcule la matrice de covariance des rendements.
        
        Justification:
        - Covariance = corrélation × volatilité_i × volatilité_j
        - Nécessaire pour calculer le risque total du portefeuille
        - Prend en compte à la fois la corrélation ET la volatilité individuelle
        """
        if self._covariance_matrix is None:
            self._covariance_matrix = self.returns_data.cov()
        return self._covariance_matrix
    
    def calculate_individual_metrics(self):
        """
        Calcule les métriques individuelles pour chaque actif.
        
        Justification: Comprendre chaque composant avant d'analyser le portefeuille global.
        Permet d'identifier les actifs les plus/moins performants et risqués.
        """
        metrics = {}
        
        for asset in self.assets:
            asset_returns = self.returns_data[asset]
            
            metrics[asset] = {
                'annual_return': asset_returns.mean() * 252,  # 252 jours de trading
                'annual_volatility': asset_returns.std() * np.sqrt(252),
                'sharpe_ratio': (asset_returns.mean() * 252 - self.risk_free_rate) / 
                               (asset_returns.std() * np.sqrt(252)),
                'max_drawdown': self._calculate_max_drawdown(asset_returns),
                'skewness': asset_returns.skew(),  # Asymétrie de la distribution
                'kurtosis': asset_returns.kurtosis()  # "Queues épaisses" de la distribution
            }
        
        return pd.DataFrame(metrics).T
    
    def calculate_portfolio_volatility(self):
        """
        Calcule la volatilité du portefeuille en tenant compte des corrélations.
        
        Justification mathématique:
        σ_portfolio² = Σᵢ Σⱼ wᵢ × wⱼ × σᵢⱼ
        Cette formule capture l'effet de diversification (réduction du risque par corrélation <1)
        """
        cov_matrix = self.calculate_covariance_matrix()
        portfolio_variance = np.dot(self.weights.T, np.dot(cov_matrix, self.weights))
        return np.sqrt(portfolio_variance * 252)  # Annualisé
    
    def calculate_portfolio_return(self):
        """
        Calcule le rendement attendu du portefeuille.
        
        Justification: Rendement = moyenne pondérée des rendements individuels.
        Simple mais fondamental pour toute analyse risque/rendement.
        """
        individual_returns = self.returns_data.mean()
        return np.dot(self.weights, individual_returns) * 252  # Annualisé
    
    def calculate_sharpe_ratio(self):
        """
        Calcule le ratio de Sharpe du portefeuille.
        
        Justification: Mesure de rendement ajusté au risque.
        Sharpe = (Rendement - Taux sans risque) / Volatilité
        Plus élevé = meilleur rendement par unité de risque pris.
        """
        portfolio_return = self.calculate_portfolio_return()
        portfolio_vol = self.calculate_portfolio_volatility()
        return (portfolio_return - self.risk_free_rate) / portfolio_vol
    
    def calculate_information_ratio(self, benchmark_returns):
        """
        Calcule l'Information Ratio vs un benchmark (ex: CAC 40).
        
        Justification: Mesure la capacité du portefeuille à battre un benchmark
        par unité de risque actif (tracking error).
        IR = (Rendement_portfolio - Rendement_benchmark) / Tracking_Error
        """
        portfolio_returns = self.get_portfolio_returns()
        excess_returns = portfolio_returns - benchmark_returns
        tracking_error = excess_returns.std() * np.sqrt(252)
        
        if tracking_error == 0:
            return 0
        
        return (excess_returns.mean() * 252) / tracking_error
    
    def _calculate_max_drawdown(self, returns_series):
        """
        Calcule le Maximum Drawdown (perte maximale depuis un pic).
        
        Justification: Mesure du risque de "perte temporaire maximale".
        Important pour comprendre les périodes difficiles que peut traverser l'investisseur.
        """
        cumulative_returns = (1 + returns_series).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown.min()
    
    def calculate_portfolio_metrics(self):
        """
        Calcule tous les métriques du portefeuille en une fois.
        
        Justification: Interface pratique pour obtenir un résumé complet.
        Évite les appels multiples et organise l'information de manière cohérente.
        """
        portfolio_returns = self.get_portfolio_returns()
        
        metrics = {
            'Annual Return': self.calculate_portfolio_return(),
            'Annual Volatility': self.calculate_portfolio_volatility(),
            'Sharpe Ratio': self.calculate_sharpe_ratio(),
            'Max Drawdown': self._calculate_max_drawdown(portfolio_returns),
            'Skewness': portfolio_returns.skew(),
            'Kurtosis': portfolio_returns.kurtosis(),
            'Best Day': portfolio_returns.max(),
            'Worst Day': portfolio_returns.min(),
            'Positive Days %': (portfolio_returns > 0).mean() * 100,
            'Volatility of Volatility': portfolio_returns.rolling(21).std().std() * np.sqrt(252)
        }
        
        return metrics
    
    def efficient_frontier(self, num_portfolios=1000):
        """
        Calcule la frontière efficiente de Markowitz.
        
        Justification mathématique:
        - Trouve tous les portefeuilles optimaux (rendement maximal pour chaque niveau de risque)
        - Base théorique de l'allocation d'actifs moderne
        - Permet de visualiser le trade-off risque/rendement optimal
        
        Algorithme: Minimise le risque pour différents niveaux de rendement cible.
        """
        expected_returns = self.returns_data.mean() * 252
        cov_matrix = self.calculate_covariance_matrix() * 252
        
        # Plage de rendements cible
        min_ret = expected_returns.min()
        max_ret = expected_returns.max()
        target_returns = np.linspace(min_ret, max_ret, num_portfolios)
        
        efficient_portfolios = []
        
        for target_return in target_returns:
            # Contraintes d'optimisation
            constraints = [
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},  # Somme poids = 1
                {'type': 'eq', 'fun': lambda x: np.dot(x, expected_returns) - target_return}  # Rendement cible
            ]
            
            # Bornes : poids entre 0 et 1 (pas de vente à découvert)
            bounds = tuple((0, 1) for _ in range(self.num_assets))
            
            # Fonction objectif : minimiser la variance
            def objective(x):
                return np.dot(x.T, np.dot(cov_matrix, x))
            
            # Optimisation
            result = minimize(
                objective, 
                x0=np.array([1/self.num_assets] * self.num_assets),  # Poids égaux comme point de départ
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                efficient_portfolios.append({
                    'Return': target_return,
                    'Volatility': np.sqrt(result.fun),
                    'Weights': result.x,
                    'Sharpe': (target_return - self.risk_free_rate) / np.sqrt(result.fun)
                })
        
        return pd.DataFrame(efficient_portfolios)
    
    def find_optimal_portfolio(self, objective='sharpe'):
        """
        Trouve le portefeuille optimal selon différents critères.
        
        Justifications des objectifs:
        - 'sharpe': Maximise le ratio rendement/risque (théorie classique)
        - 'min_volatility': Minimise le risque (portefeuille conservateur)
        - 'max_return': Maximise le rendement (portefeuille agressif)
        """
        expected_returns = self.returns_data.mean() * 252
        cov_matrix = self.calculate_covariance_matrix() * 252
        
        # Contraintes communes
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
        bounds = tuple((0, 1) for _ in range(self.num_assets))
        
        if objective == 'sharpe':
            # Maximiser le ratio de Sharpe = minimiser -Sharpe
            def objective_func(x):
                portfolio_return = np.dot(x, expected_returns)
                portfolio_vol = np.sqrt(np.dot(x.T, np.dot(cov_matrix, x)))
                return -(portfolio_return - self.risk_free_rate) / portfolio_vol
                
        elif objective == 'min_volatility':
            # Minimiser la volatilité
            def objective_func(x):
                return np.sqrt(np.dot(x.T, np.dot(cov_matrix, x)))
                
        elif objective == 'max_return':
            # Maximiser le rendement = minimiser -rendement
            def objective_func(x):
                return -np.dot(x, expected_returns)
        
        # Optimisation
        result = minimize(
            objective_func,
            x0=np.array([1/self.num_assets] * self.num_assets),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        if result.success:
            optimal_weights = result.x
            portfolio_return = np.dot(optimal_weights, expected_returns)
            portfolio_vol = np.sqrt(np.dot(optimal_weights.T, np.dot(cov_matrix, optimal_weights)))
            
            return {
                'Weights': dict(zip(self.assets, optimal_weights)),
                'Expected Return': portfolio_return,
                'Volatility': portfolio_vol,
                'Sharpe Ratio': (portfolio_return - self.risk_free_rate) / portfolio_vol,
                'Objective': objective
            }
        else:
            raise ValueError(f"Optimisation échouée: {result.message}")
    
    def calculate_diversification_ratio(self):
        """
        Calcule le ratio de diversification.
        
        Justification: Mesure l'efficacité de la diversification.
        DR = (Σ wᵢσᵢ) / σ_portfolio
        DR > 1 indique un bénéfice de diversification (réduction du risque total).
        """
        individual_vols = self.returns_data.std() * np.sqrt(252)
        weighted_avg_vol = np.dot(self.weights, individual_vols)
        portfolio_vol = self.calculate_portfolio_volatility()
        
        return weighted_avg_vol / portfolio_vol
    
    def rolling_metrics(self, window=252):
        """
        Calcule les métriques sur fenêtre glissante.
        
        Justification: Permet de voir l'évolution temporelle des métriques.
        Identifie les périodes de forte/faible performance et de changement de régime.
        Window = 252 jours = 1 an de données (standard en finance).
        """
        portfolio_returns = self.get_portfolio_returns()
        
        rolling_data = pd.DataFrame(index=portfolio_returns.index)
        rolling_data['Rolling_Return'] = portfolio_returns.rolling(window).mean() * 252
        rolling_data['Rolling_Volatility'] = portfolio_returns.rolling(window).std() * np.sqrt(252)
        rolling_data['Rolling_Sharpe'] = (rolling_data['Rolling_Return'] - self.risk_free_rate) / rolling_data['Rolling_Volatility']
        
        # Drawdown roulant
        cumulative = (1 + portfolio_returns).cumprod()
        rolling_max = cumulative.rolling(window).max()
        rolling_data['Rolling_Drawdown'] = (cumulative - rolling_max) / rolling_max
        
        return rolling_data.dropna()
    
    def stress_test_scenarios(self):
        """
        Effectue des tests de stress sur le portefeuille.
        
        Justification: Évalue la performance dans des scénarios extrêmes.
        Basé sur des événements historiques réels (crises financières).
        Essentiel pour la gestion des risques.
        """
        portfolio_returns = self.get_portfolio_returns()
        
        scenarios = {
            'Market Crash (-20%)': portfolio_returns.quantile(0.01),  # 1% pire jour
            'Bear Market (-10%)': portfolio_returns.quantile(0.05),   # 5% pires jours
            'Recession (-5%)': portfolio_returns.quantile(0.10),      # 10% pires jours
            'Normal Volatility': portfolio_returns.quantile(0.25),    # 25% pires jours
        }
        
        # Scénarios de corrélation
        correlation_matrix = self.calculate_correlation()
        avg_correlation = correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, 1)].mean()
        
        scenarios['Average Correlation'] = avg_correlation
        scenarios['Max Correlation'] = correlation_matrix.max().max()
        scenarios['Diversification Benefit'] = 1 - avg_correlation
        
        return scenarios
    
    def generate_summary_report(self):
        """
        Génère un rapport de synthèse complet.
        
        Justification: Interface unique pour obtenir toutes les informations essentielles.
        Structure logique : composition → performance → risque → optimisation.
        """
        print("="*60)
        print("           RAPPORT D'ANALYSE DE PORTEFEUILLE")
        print("="*60)
        
        # 1. Composition du portefeuille
        print("\n📊 COMPOSITION DU PORTEFEUILLE")
        print("-" * 40)
        for asset, weight in zip(self.assets, self.weights):
            print(f"{asset:>8}: {weight:>8.2%}")
        
        # 2. Métriques globales
        print("\n📈 MÉTRIQUES DE PERFORMANCE")
        print("-" * 40)
        portfolio_metrics = self.calculate_portfolio_metrics()
        for metric, value in portfolio_metrics.items():
            if 'Ratio' in metric or 'Return' in metric or 'Volatility' in metric:
                print(f"{metric:>25}: {value:>8.2%}")
            else:
                print(f"{metric:>25}: {value:>8.4f}")
        
        # 3. Diversification
        print("\n🎯 ANALYSE DE DIVERSIFICATION")
        print("-" * 40)
        div_ratio = self.calculate_diversification_ratio()
        corr_matrix = self.calculate_correlation()
        avg_corr = corr_matrix.values[np.triu_indices_from(corr_matrix.values, 1)].mean()
        
        print(f"{'Ratio de Diversification':>25}: {div_ratio:>8.2f}")
        print(f"{'Corrélation Moyenne':>25}: {avg_corr:>8.2f}")
        print(f"{'Bénéfice Diversification':>25}: {(div_ratio-1)*100:>7.1f}%")
        
        # 4. Optimisation
        print("\n⚡ PORTEFEUILLES OPTIMAUX")
        print("-" * 40)
        try:
            optimal_sharpe = self.find_optimal_portfolio('sharpe')
            optimal_min_vol = self.find_optimal_portfolio('min_volatility')
            
            print("Portefeuille Sharpe Optimal:")
            for asset, weight in optimal_sharpe['Weights'].items():
                if weight > 0.01:  # Affiche seulement poids > 1%
                    print(f"  {asset}: {weight:.2%}")
            print(f"  Sharpe Ratio: {optimal_sharpe['Sharpe Ratio']:.3f}")
            
            print("\nPortefeuille Risque Minimal:")
            for asset, weight in optimal_min_vol['Weights'].items():
                if weight > 0.01:
                    print(f"  {asset}: {weight:.2%}")
            print(f"  Volatilité: {optimal_min_vol['Volatility']:.2%}")
            
        except Exception as e:
            print(f"Optimisation non disponible: {str(e)}")
        
        # 5. Tests de stress
        print("\n⚠️  TESTS DE STRESS")
        print("-" * 40)
        stress_results = self.stress_test_scenarios()
        for scenario, value in stress_results.items():
            if isinstance(value, float) and abs(value) < 1:
                print(f"{scenario:>25}: {value:>8.2%}")
            else:
                print(f"{scenario:>25}: {value:>8.4f}")
        
        print("="*60)
        
    def plot_correlation_heatmap(self, figsize=(10, 8)):
        """
        Génère une heatmap des corrélations.
        
        Justification visuelle: Les corrélations sont mieux comprises visuellement.
        Aide à identifier rapidement les clusters d'actifs similaires.
        """
        plt.figure(figsize=figsize)
        correlation_matrix = self.calculate_correlation()
        
        sns.heatmap(
            correlation_matrix, 
            annot=True, 
            cmap='RdYlBu_r', 
            center=0,
            square=True,
            fmt='.2f',
            cbar_kws={'label': 'Corrélation'}
        )
        
        plt.title('Matrice de Corrélation des Actifs', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return plt.gcf()
    
    def plot_efficient_frontier(self, num_portfolios=1000):
        """
        Trace la frontière efficiente.
        
        Justification: Visualisation du trade-off optimal risque/rendement.
        Montre où se situe le portefeuille actuel vs les allocations optimales.
        """
        try:
            efficient_portfolios = self.efficient_frontier(num_portfolios)
            
            plt.figure(figsize=(12, 8))
            
            # Frontière efficiente
            plt.scatter(
                efficient_portfolios['Volatility'] * 100, 
                efficient_portfolios['Return'] * 100,
                c=efficient_portfolios['Sharpe'], 
                cmap='viridis', 
                alpha=0.7,
                label='Frontière Efficiente'
            )
            
            # Portefeuille actuel
            current_return = self.calculate_portfolio_return()
            current_vol = self.calculate_portfolio_volatility()
            plt.scatter(
                current_vol * 100, 
                current_return * 100, 
                color='red', 
                s=200, 
                marker='*',
                label='Portefeuille Actuel',
                edgecolor='black'
            )
            
            # Portefeuille Sharpe optimal
            max_sharpe_idx = efficient_portfolios['Sharpe'].idxmax()
            optimal_sharpe = efficient_portfolios.loc[max_sharpe_idx]
            plt.scatter(
                optimal_sharpe['Volatility'] * 100,
                optimal_sharpe['Return'] * 100,
                color='gold',
                s=200,
                marker='*',
                label='Sharpe Optimal',
                edgecolor='black'
            )
            
            plt.colorbar(label='Ratio de Sharpe')
            plt.xlabel('Volatilité Annuelle (%)', fontsize=12)
            plt.ylabel('Rendement Annuel Attendu (%)', fontsize=12)
            plt.title('Frontière Efficiente de Markowitz', fontsize=14, fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            return plt.gcf()
            
        except Exception as e:
            print(f"Erreur lors du tracé de la frontière efficiente: {str(e)}")
            return None