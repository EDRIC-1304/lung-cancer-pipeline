import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Dense, Flatten, BatchNormalization, Input
from tensorflow.keras.layers import Activation, AveragePooling2D, Concatenate, Add, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import  ImageDataGenerator
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks  import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os
import warnings
from tensorflow.keras.layers import Concatenate, Flatten, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import LearningRateScheduler

warnings.filterwarnings('ignore')

image_height, image_width = 224, 224
batch_size = 32
epochs = 20

train_dir = "/kaggle/input/chest-ctscan-images/Data/train/"
val_dir = "/kaggle/input/chest-ctscan-images/Data/test/"
test_dir = "/kaggle/input/chest-ctscan-images/Data/valid/"

# Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,  # Rescale the pixel values
    rotation_range=40,  # Rotate images by up to 40 degrees
    width_shift_range=0.3,  # Shift the image width by up to 30% of the image width
    height_shift_range=0.3,  # Shift the image height by up to 30% of the image height
    shear_range=0.3,  # Shear the image by up to 30%
    zoom_range=0.3,  # Zoom in/out by up to 30%
    horizontal_flip=True,  # Randomly flip images horizontally
    vertical_flip=True,  # Randomly flip images vertically
    brightness_range=[0.8, 1.2],  # Adjust the brightness randomly within this range
    channel_shift_range=0.2,  # Randomly shift the color channels
    fill_mode='nearest',  # How to fill in newly created pixels, nearest replicates the nearest pixel
    preprocessing_function=None  # You can add a custom function here for even more complex augmentations
)

validation_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(image_height, image_width),
    batch_size=batch_size,
    class_mode="categorical"
)

validation_data = validation_datagen.flow_from_directory(
    val_dir,
    target_size=(image_height, image_width),
    batch_size=batch_size,
    class_mode="categorical"
)

# Test Data Generator
test_datagen = ImageDataGenerator(rescale=1./255)

# Load the test data
test_data = test_datagen.flow_from_directory(
    test_dir,  # Directory with test images
    target_size=(image_height, image_width),
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False  # Important to set shuffle to False for testing
)

# Identity Block
def identity_block(input_tensor, kernel_size, filters):
    filters1, filters2, filters3 = filters
    x = Conv2D(filters1, (1, 1), padding='same')(input_tensor)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters2, kernel_size, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters3, (1, 1), padding='same')(x)
    x = BatchNormalization()(x)
    x = Add()([x, input_tensor])
    x = Activation('relu')(x)
    return x

# Convolutional Block
def conv_block(input_tensor, kernel_size, filters, strides=(2, 2)):
    filters1, filters2, filters3 = filters
    x = Conv2D(filters1, (1, 1), strides=strides)(input_tensor)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters2, kernel_size, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters3, (1, 1), padding='same')(x)
    x = BatchNormalization()(x)
    shortcut = Conv2D(filters3, (1, 1), strides=strides)(input_tensor)
    shortcut = BatchNormalization()(shortcut)
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x

# ResNet-Like Model with Identity Blocks
def reuse_learning(input_shape=(224, 224, 3), include_top=False):
    img_input = Input(shape=input_shape)
    x = Conv2D(64, (7, 7), strides=(2, 2), padding='same')(img_input)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((3, 3), strides=(2, 2))(x)

    x = conv_block(x, 3, [64, 64, 256], strides=(1, 1))
    for _ in range(2):
        x = identity_block(x, 3, [64, 64, 256])

    x = conv_block(x, 3, [128, 128, 512])
    for _ in range(3):
        x = identity_block(x, 3, [128, 128, 512])

    x = conv_block(x, 3, [256, 256, 1024])
    for _ in range(5):
        x = identity_block(x, 3, [256, 256, 1024])

    x = conv_block(x, 3, [512, 512, 2048])
    for _ in range(2):
        x = identity_block(x, 3, [512, 512, 2048])

    if include_top:
        x = GlobalAveragePooling2D()(x)
        x = Dense(1000, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(4, activation='softmax')(x)

    model = Model(inputs=img_input, outputs=x)
    return model

def chest_custom_model1(input_shape=(224, 224, 3)):
    base_resnet = reuse_learning(input_shape, include_top=False)
    
    for layer in base_resnet.layers[:150]:  
        layer.trainable = False
    
    inputs = Input(shape=input_shape)
    x = base_resnet(inputs)
    
    # Apply Global Average Pooling to match the dimensions
    x = GlobalAveragePooling2D()(x)
    
    # Add fully connected layers with L2 regularization
    x = Dense(1024, activation='relu', kernel_regularizer=l2(0.01))(x)
    x = Dropout(0.5)(x)
    
    # Final output layer with L2 regularization
    output = Dense(4, activation='softmax', kernel_regularizer=l2(0.01))(x)
    
    # Define the model
    model = Model(inputs=inputs, outputs=output)
    return model



def fuse_models(resnet_model, chest_custom_model1, input_shape=(224, 224, 3)):
    input_layer = Input(shape=input_shape)

    # Extract features from both models
    features1 = resnet_model(input_layer)
    features2 = chest_custom_model1(input_layer)

    # Flatten the features to make them compatible
    flattened_features1 = Flatten()(features1)
    flattened_features2 = Flatten()(features2)

    # Concatenate flattened features
    combined_features = Concatenate()([flattened_features1, flattened_features2])

    # Add fully connected layers after concatenation
    x = Dense(1024, activation='relu')(combined_features)
    x = Dropout(0.5)(x)
    output = Dense(4, activation='softmax')(x)

    # Define the model
    model = Model(inputs=input_layer, outputs=output)
    return model


def lr_schedule(epoch):
    initial_lr = 1e-5
    final_lr = 1e-3
    epochs_ramp_up = 10
    lr = initial_lr + (final_lr - initial_lr) * (epoch / epochs_ramp_up)
    return min(lr, final_lr)

lr_scheduler = LearningRateScheduler(lr_schedule)

from tensorflow.keras.optimizers import Adam

# Define model1 using the reuse_learning function
model1 = reuse_learning(input_shape=(224, 224, 3), include_top=False)

# Define model2 using the chest_custom_model1 function
model2 = chest_custom_model1(input_shape=(224, 224, 3))

# Fuse both models using the fuse_models function
model = fuse_models(model1, model2)

# Compile the model with the specified optimizer, loss, and metrics
optimizer = Adam(learning_rate=1e-6)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-4)
model_checkpoint = ModelCheckpoint('best_model.keras', save_best_only=True, monitor='val_loss', mode='min')
lr_scheduler = LearningRateScheduler(lr_schedule)

# Train the model
history = model.fit(
    train_data,
    epochs=epochs,
    validation_data=validation_data,
    callbacks=[early_stopping, model_checkpoint, reduce_lr,lr_scheduler]
)

# Evaluate the model on the test data
test_loss, test_accuracy = model.evaluate(test_data)

# Print the test accuracy
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.set_style("whitegrid")

# Predicting on test data
predictions = model.predict(test_data)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_data.classes
class_labels = list(test_data.class_indices.keys())

# Get the accuracy on test data
test_loss, test_accuracy = model.evaluate(test_data)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Plot some test images with their predictions
plt.figure(figsize=(12, 12))
for i in range(6):
    plt.subplot(3, 2, i+1)
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])

    # Display image
    img = test_data[0][0][i]
    plt.imshow(img)
    
    # Actual label
    actual_label = class_labels[true_classes[i]]
    
    # Predicted label
    predicted_label = class_labels[predicted_classes[i]]
    
    # Title with actual and predicted labels
    title = f"A: {actual_label}\nP: {predicted_label}\nTest Accuracy: {test_accuracy * 100:.2f}%"
    
    # Check if prediction is correct
    correct = predicted_label == actual_label
    color = "green" if correct else "red"
    
    plt.title(title, color=color)

plt.tight_layout()
plt.show()
