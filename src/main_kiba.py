import numpy as np 
import pandas as pd 
import pickle
import pickle
from gensim.models import word2vec
from mol2vec.features import mol2alt_sentence
from rdkit import Chem
from tqdm import tqdm

#%%
"Dataset acquisition"
dataset_dir = 'kiba.txt'
df = pd.read_csv(dataset_dir, header=None, sep=' ')

df.columns  = ['drug_id', 'prot_id', 'drug_smile', 'prot_seq', 'label']
df.head()

drug=df['drug_smile']
protein=df['prot_seq']
from tqdm import tqdm

"Drug-Protein- pair"
# PD_input=[]
# for i in range(df.shape[0]):
#     protein_drug=[df.iloc[i]['drug_smile'],df.iloc[i]['prot_seq']]
#     combined_string = ''.join(protein_drug)
#     PD_input.append(combined_string)
    
    
Target=df[ 'label']

#%% Word2Vec-Embedding layer

mol2vec_dir = 'model_300dim.pkl'
mol2vec_model = word2vec.Word2Vec.load(mol2vec_dir)
embedding_dimension = 300
is_debug = False
drug_embeddings = np.zeros((len(drug), embedding_dimension))
miss_words = []
hit_words = 0
bad_mol = 0
percent_unknown = []
id=0
for item in drug:
    
    flag = 0
    mol_miss_words = 0
    molecule = Chem.MolFromSmiles(item)
    
    try:
        # Get fingerprint from molecule
        sub_structures = mol2alt_sentence(molecule, 2)
    except Exception as e: 

        if is_debug: 
            print (e)
        percent_unknown.append(100)
        continue    

    # Iterate over each sub structure
    for sub in sub_structures:
    # Check to see if substructure exists
        try:
            drug_embeddings[id, :] = drug_embeddings[id, :] + mol2vec_model.wv[sub]            
            hit_words = hit_words + 1
        # If not, replace with UNK (unknown)
        except Exception as e:
            if is_debug : 
                print ("Sub structure not found")
                print (e)
            drug_embeddings[id, :] = drug_embeddings[id, :] + mol2vec_model.wv['UNK']
            miss_words.append(sub)
            flag = 1
            mol_miss_words = mol_miss_words + 1

    percent_unknown.append((mol_miss_words / len(sub_structures)) * 100)
    id=id+1
    if flag == 1:
        bad_mol = bad_mol + 1 
#%%

# import numpy as np

# # Define the mapping of amino acids to indices
# amino_acid_to_index = {amino_acid: i for i, amino_acid in enumerate("ACDEFGHIKLMNPQRSTVWY")}

# # Initialize an empty list to store one-hot encoded amino acids
# one_hot_encoded_sequence = []
# for seqence in protein:
#     for amino_acid in seqence:
#         if amino_acid in amino_acid_to_index:
#             vector = [0] * len(amino_acid_to_index)
#             vector[amino_acid_to_index[amino_acid]] = 1
#             one_hot_encoded_sequence.append(vector)

# # Convert the list of one-hot encoded vectors to a NumPy array
# one_hot_encoded_array = np.array(one_hot_encoded_sequence)

#%%
from sklearn.feature_extraction.text import CountVectorizer
vectorizer=CountVectorizer()
data_corpus=protein
vocabulary=vectorizer.fit(data_corpus)
X= vectorizer.transform(data_corpus)
vector=X.toarray()
#%% Combine both datas
# combined_array = np.concatenate((drug_embeddings, vector))

PD_input=[]
for i in range(len(vector)):
    combined_array = np.concatenate((drug_embeddings[i,:], vector[i,:]))
    PD_input.append(combined_array)
    



#%% Normalization of data
from sklearn.preprocessing import StandardScaler

# Assuming you have a DataFrame 'df' with features to normalize
scaler = StandardScaler()
normalized_df = scaler.fit_transform(PD_input)

PD_input=np.array(normalized_df)
# %%
import numpy as np
from sklearn.datasets import make_classification
from imblearn.over_sampling import SMOTE
from sklearn.cluster import KMeans
from collections import Counter

# # # Generate a sample imbalanced dataset
# X, y = make_classification(n_classes=2, class_sep=2,
#                             weights=[0.1, 0.9], n_informative=3,
#                             n_redundant=1, flip_y=0, n_features=20,
#                             n_clusters_per_class=1, n_samples=1000, random_state=42)

X=PD_input
y=np.array(Target)
mean_value = np.mean(y)
y = np.where(y > mean_value, 1, 0)

print("Original class distribution:", Counter(y))

# Apply K-Means clustering to the minority class
X_minority = X[y == 1]
kmeans = KMeans(n_clusters=2, random_state=42)  # You can adjust the number of clusters
kmeans.fit(X_minority)
X_clustered = kmeans.cluster_centers_

# Apply SMOTE to the clustered minority class
smote = SMOTE(sampling_strategy='auto', random_state=42)
# smote = SMOTE(random_state = 2)
X_resampled, y_resampled = smote.fit_resample(X, y.ravel())



print("Balanced class distribution:", Counter(y_resampled))
#%% Test train split

from sklearn.model_selection import train_test_split

# Splitting the data into training and test sets (e.g., 80-20 split)
X_train, X_test, y_train, y_test = train_test_split(PD_input, np.array(Target), test_size=0.3, random_state=42)

#%% convolutional self attention based long short time memory (2DCNN-SA-LSTM)

import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, LayerNormalization, Attention, LSTM, Dense
from tensorflow.keras.models import Model

# Define the input shape (adjust this based on your data)
input_shape = (X_train.shape[1], 1)

# Input layer
input_layer = Input(shape=input_shape)

# 1D Convolutional layers
conv1 = Conv1D(filters=32, kernel_size=3, activation='relu', padding='same')(input_layer)
conv2 = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(conv1)
conv3 = Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(conv2)

# Attention layer
attention_layer = Attention()([conv3, conv3])
attention_layer = LayerNormalization(epsilon=1e-6)(attention_layer + conv3)

# LSTM layer
lstm_layer = LSTM(units=64, return_sequences=True)(attention_layer)

# Output layer (adjust units and activation based on your task)
# Fully connected layer for prediction
dense = Dense(128, activation='relu')(lstm_layer)
output = Dense(1, activation='linear')(dense)  # Assuming a regression task

# Create the model
model = Model(inputs=input_layer, outputs=output)

"Hyper parameter Optimization"
import hyper_parameter_optimizer 
optimizer = hyper_parameter_optimizer.HBOOptimizer()

# Compile the model
model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae'])
# model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# Display the model summary
model.summary()

# Train the model
# history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=100, batch_size=32)

# Ypred=model.predict(X_test)
# y__pred=Ypred[:,1]
# np.save('Ypred_pro.npy',y_pred)
# %%
# import pickle

# # Specify the filename for your pickle file
# pickle_filename = "model_history.pkl"

# # Save the history to the pickle file
# with open(pickle_filename, 'wb') as file:
#     pickle.dump(history.history, file)


  
#%%
import seaborn as sns
import matplotlib.pyplot as plt
y_pred=np.load('Ypred_pro.npy',allow_pickle=True)
# Example data
x =y_test # Independent variable
y = y_pred # Dependent variable

# Create a scatter plot with regression line
sns.regplot(x=x, y=y, scatter_kws={"color": "blue"}, line_kws={"color": "red"},label='MSE=0.1058')
plt.legend(loc='upper left') 
# Label axes and set a title
plt.xlabel("Actual Values")
plt.ylabel("Predicted values")
# Show the plot
plt.show()    
#%%  
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, average_precision_score
from sklearn.model_selection import cross_val_predict, KFold


# Assuming you have your model predictions (predicted_values) and true labels (true_labels)
# You would replace these with your actual data.

# Example data:
predicted_values =y_pred
true_labels = y_test

# Calculate MSE
mse = mean_squared_error(true_labels, predicted_values)

# Calculate R-squared (R^2)
r2 = r2_score(true_labels, predicted_values)

# Calculate Root Mean Squared Error (RMSE)
rmse = np.sqrt(mse)
print("MSE:", mse)
print("R^2:", r2)
print("RMSE:", rmse)


#%% import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.metrics import roc_auc_score
# Assuming you have binary true labels (0s and 1s) and predicted probabilities or scores
true_labels = np.array(y_test)
# Create a new array where values above the mean are set to 1 and values below or equal to the mean are set to 0
true_labels = np.where(true_labels > mean_value, 1, 0)

predicted_scores = np.array(y_pred)


# Calculate Precision-Recall curve
precision, recall, thresholds = precision_recall_curve(true_labels, predicted_scores)

# Calculate the area under the PR curve (AUPR)
aupr = average_precision_score(true_labels, predicted_scores)

c_index = roc_auc_score(true_labels, predicted_values)
print("Concordance Index (C-index):",c_index)
print("aupr:",aupr)
# Plot the PR curve
plt.figure(figsize=(8, 6))
plt.plot(recall, precision,marker='o', color='b', lw=2, label='AUPR=  0.9156')
plt.xlabel('Recall',fontname = "Times New Roman",fontweight='bold',fontsize=15)
plt.ylabel('Precision',fontname = "Times New Roman",fontweight='bold',fontsize=15)
# plt.title(f'Precision-Recall Curve (AUPR={aupr:.2f})')
plt.legend(loc='lower left')
plt.grid(True)
plt.show()

#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from acc_loss_ import acc_loss
# Specify the filename for your pickle file
pickle_filename = "model_history.pkl"

# Load the history from the pickle file
with open(pickle_filename, 'rb') as file:
    history = pickle.load(file)

"------------------------------------------------"
training_acc=history['accuracy']

validation_acc=history['val_accuracy']

training_loss=history['loss']

validation_loss=history['val_loss']




# Accuracy subplot
acc_loss(y_pred)
# Display the plots
plt.tight_layout()
plt.show()
