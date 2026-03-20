#%% Imports and Configurations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import umap
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
try:
    import hdbscan
except Exception:
    hdbscan = None
import warnings
warnings.filterwarnings("ignore")
import seaborn as sns
import matplotlib.cm as cm
import matplotlib.patches as patches
import os
from itertools import product

def optimize_hdbscan(embedding, param_grid, scoring='silhouette'):
    """
    Optimize HDBSCAN parameters via grid search on a given 2D embedding.
    
    Parameters
    ----------
    embedding : np.ndarray
        2D embedding of shape (n_samples, 2) or similar, e.g., UMAP output.
    param_grid : dict
        Dictionary specifying lists of parameter values to search over, e.g.:
            {
                'min_cluster_size': [50, 100],
                'min_samples': [5, 10],
                'cluster_selection_epsilon': [0.0, 0.1, 0.2]
            }
    scoring : str, optional
        Which metric to optimize:
          - 'silhouette': maximize silhouette score (default)
          - 'dbi': minimize Davies–Bouldin index
          - 'combined': a custom combination of silhouette and DBI

    Returns
    -------
    best_params : dict
        Dictionary of parameter values that yielded the best score.
    best_labels : np.ndarray
        The cluster labels from HDBSCAN using the best parameters.
    best_score : float
        The best metric score found.
    """

    best_score = -np.inf  # For maximizing; if minimizing DBI, we'll invert the metric
    best_params = None
    best_labels = None

    # Prepare parameter names
    min_cluster_sizes = param_grid.get('min_cluster_size', [50])
    min_samples_list = param_grid.get('min_samples', [10])
    epsilons = param_grid.get('cluster_selection_epsilon', [0.0])

    for mcs, ms, eps in product(min_cluster_sizes, min_samples_list, epsilons):
        if hdbscan is None:
            n_clusters = max(2, min(8, int(np.sqrt(len(embedding)))))
            labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(embedding)
        else:
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=mcs,
                min_samples=ms,
                cluster_selection_epsilon=eps,
                metric='euclidean'  # or 'cosine' if appropriate
            )
            labels = clusterer.fit_predict(embedding)

        # Ignore noise points (-1) for scoring
        mask = labels != -1
        # Must have at least 2 samples to compute silhouette/DBI
        if np.sum(mask) > 1 and len(set(labels[mask])) > 1:
            sil = silhouette_score(embedding[mask], labels[mask])
            dbi = davies_bouldin_score(embedding[mask], labels[mask])
        else:
            # If there's too much noise or only 1 cluster, set a default
            sil = -1.0
            dbi = 9999.0

        # Decide on the metric to optimize
        if scoring == 'silhouette':
            # We want to maximize silhouette
            metric_val = sil
        elif scoring == 'dbi':
            # We want to minimize DBI, so invert it (bigger is worse)
            metric_val = -dbi
        elif scoring == 'combined':
            # Example: combine both. This is arbitrary—tweak as needed.
            # We want high silhouette, low DBI => e.g. silhouette - dbi
            metric_val = sil - dbi
        else:
            raise ValueError("scoring must be 'silhouette', 'dbi', or 'combined'")

        # Check if this is our best score so far
        if metric_val > best_score:
            best_score = metric_val
            best_params = {
                'min_cluster_size': mcs,
                'min_samples': ms,
                'cluster_selection_epsilon': eps
            }
            best_labels = labels

        print(f"Tested params: min_cluster_size={mcs}, min_samples={ms}, "
              f"cluster_selection_epsilon={eps} => silhouette={sil:.4f}, dbi={dbi:.4f}, combined={metric_val:.4f}")

    return best_params, best_labels, best_score

def show_cluster_examples(df, labels, text_col='clean_evidence', max_examples=5):
    """
    Print sample text examples for each cluster.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing your text data.
    labels : array-like
        Cluster labels for each row of df. Must align with df.index.
    text_col : str
        Name of the column in df containing the text (e.g., 'clean_evidence').
    max_examples : int
        How many examples to print per cluster.
    """
    unique_labels = sorted(set(labels))
    for cluster_label in unique_labels:
        if cluster_label == -1:
            # Decide if you want to skip noise or show it
            continue
        
        # Subset the DataFrame for the current cluster
        cluster_df = df[labels == cluster_label]
        n_samples = len(cluster_df)
        if n_samples == 0:
            continue
        
        print(f"\n=== Cluster {cluster_label} ===")
        print(f"Total examples in this cluster: {n_samples}")
        
        # Show random sample of up to `max_examples` rows
        sample_df = cluster_df.sample(min(n_samples, max_examples), random_state=42)
        for idx, row in sample_df.iterrows():
            print(f"- {row[text_col]}")
        print("-"*80)


def label_clusters_with_llm(df, labels, client, 
                           text_col='clean_evidence', 
                           max_examples=15,
                           model_name="gpt-4o-2024-08-06"):
    """
    Uses Azure OpenAI to label each cluster by sending sample text examples.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with text data in `text_col`.
    labels : np.ndarray or pd.Series
        Cluster labels aligned with df.index (HDBSCAN, K-Means, etc.).
    client : AzureOpenAI
        Your Azure OpenAI client instance (from azure.openai import AzureOpenAI).
    text_col : str
        Column name in df containing the text/symptoms (default: 'clean_evidence').
    max_examples : int
        Number of text examples to include in the prompt per cluster (default: 15).
    model_name : str
        Name of the Azure OpenAI model to use (default: 'gpt-4o-2024-08-06').
        
    Returns
    -------
    cluster_labels : list of ClusterLabel
        A list of pydantic ClusterLabel objects with cluster_id and label.
    """
    # Collect unique clusters (excluding -1 if you don't want to label noise)
    unique_clusters = sorted(set(labels) - {-1})
    
    from pydantic import BaseModel

    class ClusterLabel(BaseModel):
        cluster_id: int
        label: str
    
    cluster_label_objects = []
    
    for cluster_id in unique_clusters:
        # Gather examples for this cluster
        cluster_df = df[labels == cluster_id]
        n_samples = len(cluster_df)
        if n_samples == 0:
            continue
        
        # Randomly sample up to max_examples
        sample_size = min(n_samples, max_examples)
        sample_rows = cluster_df.sample(sample_size, random_state=42)
        examples_text = sample_rows[text_col].tolist()
        
        # Build the chat messages
        # system prompt: instructions for labeling
        system_message = {
            "role": "system",
            "content": (
                "You are a helpful assistant. You receive a set of text samples "
                "that belong to the same cluster of medical symptoms. Please "
                "suggest a short, descriptive label for the cluster based on the examples."
            )
        }
        # user message: includes the cluster ID and text examples
        user_message = {
            "role": "user",
            "content": (
                f"Cluster ID: {cluster_id}\n\n"
                f"Here are {sample_size} text examples from this cluster:\n"
                + "\n".join([f"- {ex}" for ex in examples_text])
                + "\n\nPlease return a JSON with 'cluster_id' and 'label'. "
                  "The 'label' should be a concise descriptor of the cluster."
            )
        }
        
        # Call Azure OpenAI
        response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[system_message, user_message],
            temperature=0,
            response_format=ClusterLabel  # The pydantic model
        )

        parsed_obj = response.choices[0].message.parsed
        cluster_label_objects.append(parsed_obj)
    
    return cluster_label_objects

def plot_clusters_with_numbers(X_2d, labels, title="Clusters", save_path=None):
    """
    Plots points colored by cluster with cluster numbers at centroids.
    Optimized for PDF export with editable text.
    """
    # Exclude noise points
    noise_mask = (labels == -1)
    unique_clusters = sorted(set(labels) - {-1})
    n_clusters = len(unique_clusters)

    # Create figure with specific DPI to avoid rasterization
    plt.figure(figsize=(7, 7))
    
    # Set up the plot with minimal elements
    ax = plt.gca()
    ax.set_rasterization_zorder(1)  # Rasterize only the scatter points
    
    # Discrete colormap
    cmap = cm.get_cmap('tab20', n_clusters)
    
    # Plot points for each cluster
    for i, cluster_id in enumerate(unique_clusters):
        cluster_points = X_2d[labels == cluster_id]
        if cluster_points.shape[0] < 2:
            continue
            
        # Plot points (rasterized)
        ax.scatter(cluster_points[:,0], cluster_points[:,1], 
                  c=[cmap(i)], s=5, alpha=1,
                  rasterized=True, zorder=0)  # Ensure points are rasterized
        
        # Add text (vectorized)
        center = cluster_points.mean(axis=0)
        ax.text(center[0], center[1], str(cluster_id),
               ha='center', va='center',
               fontsize=14, color='black', weight='bold',
               zorder=2)  # Keep text vectorized

    # Vectorized elements
    ax.set_xlabel('UMAP 1', fontsize=16)
    ax.set_ylabel('UMAP 2', fontsize=16)
    ax.set_title(title, fontsize=16, pad=20)
    
    # Adjust tick label sizes
    ax.tick_params(axis='both', which='major', labelsize=16)
    
    # Clean up unnecessary elements
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    # Save with specific PDF settings
    if save_path:
        plt.savefig(save_path,
                format='pdf',
                dpi=300,
                bbox_inches='tight',
                transparent=True,
                metadata={'Creator': None, 'Producer': None},  # Remove metadata
                )
        plt.close()  # Close the figure to free memory
    else:
        plt.show()

def plot_cluster_labels(labels, cluster_names, title="Cluster Descriptions", save_path=None):
    """
    Creates a simple list of cluster numbers and their descriptions,
    color-coded to match the clusters.
    
    Parameters
    ----------
    labels : array-like
        Cluster labels.
    cluster_names : dict
        Maps cluster_id -> descriptive string (from LLM).
    title : str
        Plot title.
    """
    unique_clusters = sorted(set(labels) - {-1})
    n_clusters = len(unique_clusters)
    
    # Use same colormap as cluster plot
    cmap = cm.get_cmap('tab20', n_clusters)
    
    plt.figure(figsize=(10, max(4, len(unique_clusters) * 0.3)))
    plt.axis('off')  # Hide axes
    
    # Create color-coded labels
    y_pos = 0.9
    for i, cluster_id in enumerate(unique_clusters):
        label_text = f"{cluster_id}. {cluster_names.get(cluster_id, '')}"
        plt.text(0.1, y_pos - i*0.05, label_text,
                fontsize=16,
                color=cmap(i),
                fontweight='bold',
                fontfamily='monospace')  # Using monospace for better alignment
    
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path,
                format='pdf',
                dpi=300,
                bbox_inches='tight',
                transparent=True,
                metadata={'Creator': None, 'Producer': None})
        plt.close()
    else:
        plt.show()


# %% 4) Plot the distribution of clusters across diagnoses
def plot_cluster_distribution(df, hdbscan_labels, cluster_label_results, save_path=None):
    """
    Plot the distribution of clusters across diagnoses.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'diagnosis' and 'PatientID' columns
    hdbscan_labels : array-like
        Cluster labels from HDBSCAN
    cluster_label_results : list
        List of LLM responses containing cluster labels
    save_path : str, optional
        Path to save the plot as PDF. If None, plot is displayed instead.
    """
    # Create a DataFrame with diagnosis and cluster labels
    cluster_df = pd.DataFrame({
        'diagnosis': df['diagnosis'],
        'cluster': hdbscan_labels,
        'PatientID': df['PatientID']
    })

    # Filter out noise points
    cluster_df = cluster_df[cluster_df['cluster'] != -1]

    # Create a mapping of cluster numbers to labels
    cluster_labels = {}
    for item in cluster_label_results:
        if isinstance(item, dict):
            cluster_id = item.get('cluster_id')
            label = item.get('label')
        else:
            cluster_id = getattr(item, 'cluster_id', None)
            label = getattr(item, 'label', None)
        if cluster_id is not None and label is not None:
            cluster_labels[int(cluster_id)] = str(label)

    if not cluster_labels:
        for cluster_id in sorted(set(hdbscan_labels) - {-1}):
            cluster_labels[int(cluster_id)] = f"Cluster {cluster_id}"

    # Calculate percentages
    patient_clusters = cluster_df.groupby(['diagnosis', 'cluster'])['PatientID'].nunique()
    total_patients = df.groupby('diagnosis')['PatientID'].nunique()
    props = (patient_clusters.unstack() / total_patients.values.reshape(-1, 1)) * 100

    # Rename columns with cluster labels
    props.columns = [cluster_labels.get(i, f"Cluster {i}") for i in props.columns]

    # Calculate absolute differences between AD and bvFTD/FTD
    baseline_name = 'FTD' if 'FTD' in props.index else 'bvFTD'
    diffs = abs(props.loc['AD'] - props.loc[baseline_name])
    # Sort columns by difference
    props = props[diffs.sort_values(ascending=False).index]

    # Create figure
    plt.figure(figsize=(20, 10))
    
    # Plot lines for each diagnosis with grey/black colors
    line_colors = ['black', 'grey']
    for idx, diagnosis in enumerate(props.index):
        plt.plot(range(len(props.columns)), props.loc[diagnosis], 
                marker='o', linewidth=3, markersize=12, 
                label=diagnosis,
                color=line_colors[idx])

    # Customize the plot
    plt.title('Symptom Cluster Distribution by Diagnosis (Sorted by Difference)', 
             fontsize=18, pad=20)
    plt.ylabel('Percentage of Patients (%)', fontsize=16, labelpad=10)

    # Set x-axis labels
    plt.xticks(range(len(props.columns)), props.columns, rotation=45, ha='right', fontsize=16)

    # Add legend
    plt.legend(fontsize=16, title='Diagnosis', title_fontsize=16)

    # Add grid
    plt.grid(True, linestyle='--', alpha=0.2)

    # Remove top and right spines
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)

    # Format y-axis as percentage and increase tick label size
   
    plt.gca().tick_params(axis='y', labelsize=18)
    plt.gca().tick_params(axis='x', labelsize=18)

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path,
                    format='pdf',
                    dpi=300,
                    bbox_inches='tight',
                    transparent=True,
                    metadata={'Creator': None, 'Producer': None})
        plt.close()
    else:
        plt.show()

