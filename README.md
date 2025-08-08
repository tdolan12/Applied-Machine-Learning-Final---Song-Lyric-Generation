# Song Lyrics Generation – W207 Fall 2023 Final Project
_Authors: Thomas Dolan, Benjamin Heuberger, David Scaperoth, Abraham Yang_  

![Applied-Machine-Learning-Final---Song-Lyric-Generation](w207_FinalProject_Image.png)

In the notebook directory there are example Jupyter Notebooks.  Below are the descriptions.

| Notebook Name | Description |
| -------- | -------  | 
| nanoGPT_lyrics.ipynb | Trains GPT models using lyrics data from three artists and generates new songs using these models. | 
| Evaluate_Plagarism.ipynb | Evaluates plagiarism of generated data at the song and model level.   | 
| Embedding_Evaluation.ipynb | Create / load Embeddings of target artist corpus and model generated corpus (see data directory).  Clustering and Similarity to Target Artist Explored. | 
| Sentiment_Analysis_FINAL.ipynb | Description here | 

The notebook nanoGPT_lyrics.ipynb trains a variety of different GPT models for a variety of different artists. These models were trained using a framework adapted from Andre Karpathy's nanoGPT repo. This forked repo with everything needed for training models can be found here: [https://github.com/b-heuberger/nanoGPT_lyrics](url). 

The Evaluate_Plagarism notebook used content from the article https://towardsdatascience.com/simple-plagiarism-detection-in-python-2314ac3aee88 for visualizing plagiarism at the song level and modified code from https://www.geeksforgeeks.org/print-longest-common-substring/ to find plagiarism sequences of generated data. 

## Artist Dataset Generation

To run a basic example where you fetch lyrics <br>
```
python GeniusLyricsData.py --artist_name "Bob Dylan" --max_songs 5
```

You should see the following...<br>
```
Searching for songs by Bob Dylan...

Song 1: "10,000 Men"
Song 2: "2 X 2"
Song 3: "32-20 Blues"
Song 4: "4th Time Around"
Song 5: "900 Miles from My Home"

Reached user-specified song limit (5).
Done. Found 5 songs.
Lyrics for Bob Dylan have been added to the dictionary.
Dropped 0 songs for Bob Dylan
```

## Artist Embedding Generation

Create embeddings from text lyrics (see data/ folder)
```
import embeddings as TextEmbeddings
emb = TextEmbeddings()
# save as data/Bob_Dylan_lyrics_embeddings.pkl
emb.create_embeddings('data/Bob_Dylan_lyrics.yaml')
```

Load  embeddings from a .pkl file
```
import embeddings as TextEmbeddings
emb = TextEmbeddings()
emb.load('data/Bob_Dylan_lyrics_embeddings.pkl')
```

Get access to embedding matrix of size (N,384) where N is the number of songs and 384 is the embedding size of the default encoder.
```
emb.embedding_matrix
```

Compare Embeddings 
```
# Exact snippet from Bob Dylan's song "10,000 Men"
random_query = \
"""
Ten thousand men on a hill
Ten thousand men on a hill
Some of ''em going down, some of ''em gonna get killed
"""
# Returns a list of scores from all songs (from 0 to 1.0 where 1.0 is a perfect match)
emb.compare(random_query)
# returns a dictionary of song names and their respective scores.
emb.get_top_n_scores(n=5)
```
Example output from get_top_n_scores
```
[{'label': '10,000 Men', 'score': 0.5099813938140869, 'data': ''},
 {'label': 'Let Me Die in My Footsteps',
  'score': 0.4494226574897766,
  'data': ''},
 {'label': 'Poor Lazarus (The Minnesota Tapes)',
  'score': 0.40746039152145386,
  'data': ''},
 {'label': 'Two Soldiers', 'score': 0.40566641092300415, 'data': ''},
 {'label': 'The Death of Emmett Till (Witmark Demo - 1962)',
  'score': 0.4021422863006592,
  'data': ''}]
```


Image References above: <br>
[1] https://www.flaticon.com/free-icon/sentiment-analysis_9850875?related_id=9850865<br>
[2] https://txt.cohere.com/text-embeddings/<br>
[3] https://www.flaticon.com/free-icon/text-mining_9422790<br>
