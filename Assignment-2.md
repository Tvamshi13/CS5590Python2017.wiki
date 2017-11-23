Deep learning Assignment 2

The agenda of this project is to differentiate Kaggle Consumer Financial complaints. This data was picked as it was readily available with respect to the usage for CNN.
• This report uses the financial complaints of several users from the United States on financial products and company responses ,thereby categorize them into certain categories.
Convolutional Neural Network and Word Embeddings on Tensorflow is being used to classify the type of complaints by reading the consumer narrated complaint.
As per the model, this is a multi-class text classification. And we classify the complaints into 11 classes.


Workflow:
Pre processing the data: On a simple basis, the sentences are fed into the model where each unique word is extracted. Later these words are built into a matrix, while every word is assigned a row.
Training the data: The model is trained using the train.py file and parameters.json.
train.py ./data/consumer_complaints.csv.zip ./parameters.json
During the training, a directory will be created and the trained model will be saved in the same directory.
In our case, we have 3 sets of training data created to work out on the tensorboard.
We can see how the trained model is loaded with the checkpoints of 1000 samples. This is done on a small sample dataset with the accuracy of 67.3%.
The interesting part while training the data is that we encounter a variety of accuracies ranging from the least to the maximum. This represents that the level of regression that is being used in the training model.

![](https://github.com/Tvamshi13/CS5590Python2017/blob/master/DeepLearning/Assignment%202/Documentation/Screenshot_2.png)

Prediction analysis:
Providing the model directory which was created while running train.py and new data to predict.py
python3 predict.py ./trained_model_directory/ new_data.file

Output will be a product which is enlisted under the parameters object which consists of
As we see from the graphs, as the quantity of data is increasing, we see a sharp decrease in the loss parameters of our network parameters.

![](https://github.com/Tvamshi13/CS5590Python2017/blob/master/DeepLearning/Assignment%202/Documentation/Screenshot_4.png)

At the same time, the accuracy of the complaints processing increased exponentially while dealing with more number of data scales.

![](https://github.com/Tvamshi13/CS5590Python2017/blob/master/DeepLearning/Assignment%202/Documentation/Screenshot_5.png)

Input dataset:
The input data is as follows. The received complaint data is tabulated in the form of received date, related product, issue, company, company location, etc
Network Visualization:
The graph below shows the network connections between accuracy, loss and the dropouts.
We can see how the dropout function restricts a certain amount of neurons on a completely stochastic basis.

![](https://github.com/Tvamshi13/CS5590Python2017/blob/master/DeepLearning/Assignment%202/Documentation/Screenshot_3.png)

Conclusion:
From the above example of dataset with 11 classes on complaints basis, we can see that the CNN performs pretty simple to implement on a specified task and is computationally efficient.
However, when we apply CNN to images, , there is more probability that the pixels in an image vicinity are more likely to be related than pixels far away. This comes at the cost of inefficient neurons. However, we can optimize this situation if we don’t directly map the far-away pixels to the same neuron.
References:
https://github.com/jiegzhan/multi-class-text-classification-cnn