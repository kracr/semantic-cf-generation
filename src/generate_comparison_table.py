import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

def create_comparison_image():
    # Load the results
    df = pd.read_csv('outputs/results_table_y_vaso.csv')
    
    # We want to format the table to compare SCE vs DiCE for each patient
    # We will pick metrics: Validity, Plausibility, L1 Dist, Sparsity, Time(ms), OVS
    
    # Create a structured list for the table
    table_data = []
    
    # We will format numbers nicely
    for _, row in df.iterrows():
        patient_id = f"Patient {int(row['patient_idx'])}"
        
        # SCE Row
        sce_row = [
            patient_id, "SCE (Ours)",
            "100%" if row['sce_validity'] == 1 else "0%",
            f"{row['sce_plausibility']:.1f}",
            f"{row['sce_l1']:.2f}",
            f"{int(row['sce_sparsity'])}",
            f"{int(row['sce_time_ms'])}",
            f"{row['sce_ovs']:.4f}"
        ]
        
        # DiCE Row
        dice_row = [
            "", "DiCE-ML",
            "100%" if row['dice_validity'] == 1 else "0%",
            f"{row['dice_plausibility']:.1f}",
            f"{row['dice_l1']:.2f}",
            f"{int(row['dice_sparsity'])}",
            f"{int(row['dice_time_ms'])}",
            f"{row['baseline_ovs']:.4f}"
        ]
        
        table_data.append(sce_row)
        table_data.append(dice_row)
        
    # Calculate Averages
    avg_sce = [
        "AVERAGE", "SCE (Ours)",
        f"{df['sce_validity'].mean() * 100:.0f}%",
        f"{df['sce_plausibility'].mean():.1f}",
        f"{df['sce_l1'].mean():.2f}",
        f"{df['sce_sparsity'].mean():.1f}",
        f"{df['sce_time_ms'].mean():.0f}",
        f"{df['sce_ovs'].mean():.4f}"
    ]
    avg_dice = [
        "", "DiCE-ML",
        f"{df['dice_validity'].mean() * 100:.0f}%",
        f"{df['dice_plausibility'].mean():.1f}",
        f"{df['dice_l1'].mean():.2f}",
        f"{df['dice_sparsity'].mean():.1f}",
        f"{df['dice_time_ms'].mean():.0f}",
        f"{df['baseline_ovs'].mean():.4f}"
    ]
    table_data.append(avg_sce)
    table_data.append(avg_dice)
    
    columns = ["Patient ID", "Method", "Validity (%)", "Plausibility (KDE LL)", "Proximity (L1)", "Sparsity", "Test Time (ms)", "Ontology Violation (OVS)"]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=columns, cellLoc='center', loc='center')
    
    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    
    # Colors for rows
    for i in range(len(table_data) + 1):
        for j in range(len(columns)):
            cell = table[i, j]
            if i == 0:
                cell.set_facecolor('#4CAF50')
                cell.set_text_props(weight='bold', color='white')
            elif i >= len(table_data) - 1: # Average rows
                if 'SCE' in table_data[i-1][1]:
                    cell.set_facecolor('#E8F5E9')
                    cell.set_text_props(weight='bold')
                else:
                    cell.set_facecolor('#F5F5F5')
                    cell.set_text_props(weight='bold')
            elif i % 2 != 0: # SCE Rows
                cell.set_facecolor('#E8F5E9')
            else: # DiCE rows
                cell.set_facecolor('#F5F5F5')
                
    plt.title("Comparative Analysis: Semantic Counterfactual Explanations vs. DiCE-ML (Nagesh et al. 2023 format)", 
              fontweight='bold', fontsize=14, y=0.9)
    
    # Save Image
    os.makedirs('report', exist_ok=True)
    img_path = 'report/comparison_table.png'
    plt.savefig(img_path, bbox_inches='tight', dpi=300)
    print(f"Table successfully saved to {img_path}")

if __name__ == "__main__":
    create_comparison_image()
