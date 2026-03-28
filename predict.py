import cv2
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dropout, Flatten, Dense

# Define model architecture
def create_model(input_shape=(48, 48, 1)):
    model = Sequential()
    model.add(Conv2D(6, (5, 5), input_shape=input_shape, padding='same', activation='relu'))
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Conv2D(16, (5, 5), padding='same', activation='relu'))
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(6, activation='softmax'))
    return model

# Load models
LBP_model = create_model()
LBP_model.load_weights('lbp_model.weights.h5')
sigmoid_svc = pickle.load(open('sigmoid_svc.pkl', 'rb'))
extract = tf.keras.Model(LBP_model.inputs, LBP_model.layers[-2].output)

def Binarypattern(im):
    img = np.zeros_like(im)
    n = 3
    for i in range(0, im.shape[0] - n):
        for j in range(0, im.shape[1] - n):
            x = im[i:i+n, j:j+n]
            center = x[1, 1]
            img1 = (x >= center) * 1.0
            img1_vector = img1.T.flatten()
            img1_vector = np.delete(img1_vector, 4)
            digit = np.where(img1_vector)[0]
            num = np.sum(2**digit) if len(digit) >= 1 else 0
            img[i+1, j+1] = num
    return img

def predict_emotion(image_path, emotions=['fear', 'surprise', 'sadness', 'happiness', 'anger', 'disgust']):
    # Load and preprocess
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (48, 48)).astype('float32') / 255
    
    # Extract LBP
    img_lbp = Binarypattern(img)
    img_lbp_reshaped = img_lbp[np.newaxis, ..., np.newaxis]
    
    # Get CNN features
    cnn_features = extract.predict(img_lbp_reshaped, verbose=0)
    
    # Get scores (decision function)
    scores = sigmoid_svc.decision_function(cnn_features)[0]
    
    # Best prediction
    best_emotion = emotions[np.argmax(scores)]
    
    return scores

def predict_emotion_from_frame(frame, emotions=['fear', 'surprise', 'sadness', 'happiness', 'anger', 'disgust']):
    """
    Predicts emotion from a given OpenCV frame (grayscale or color).
    """
    # Convert to grayscale if needed
    if len(frame.shape) == 3 and frame.shape[2] == 3:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        img = frame.copy()
    
    # Resize and normalize
    img = cv2.resize(img, (48, 48)).astype('float32') / 255.0
    
    # Extract LBP features
    img_lbp = Binarypattern(img)
    img_lbp_reshaped = img_lbp[np.newaxis, ..., np.newaxis]
    
    # CNN feature extraction
    cnn_features = extract.predict(img_lbp_reshaped, verbose=0)
    
    # Get scores using the classifier
    scores = sigmoid_svc.decision_function(cnn_features)[0]
    
    # Display results
    for emotion, score in zip(emotions, scores):
        print(f"{emotion:<15} {score:<10.4f}")
    
    # Return the top prediction
    best_emotion = emotions[np.argmax(scores)]
    
    return best_emotion

if __name__ == "__main__":
    predict_emotion('thumb.jpg')