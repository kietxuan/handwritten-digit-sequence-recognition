"""Architecture extracted from the original experiment notebook."""
from keras.models import Model
from keras.layers import (Input, Conv2D, MaxPooling2D, Reshape, Dense, Embedding, Bidirectional, LSTM, AdditiveAttention, Concatenate, BatchNormalization, Activation)


def build_cnn_bilstm_attention(img_shape, max_output_length, vocab_size):
    IMG_SHAPE = img_shape
    MAX_OUTPUT_LENGTH = max_output_length
    VOCAB_SIZE = vocab_size
    units = 128

    # Encoder (CNN + BiLSTM)
    img_input = Input(shape=IMG_SHAPE)                                       # (28, 224, 1)
    x = Conv2D(32, (3, 3), padding='same', use_bias=False)(img_input)        # (28, 224, 32)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2, 2))(x)                                              # (14, 112, 32)
    x = Conv2D(64, (3, 3), padding='same', use_bias=False)(x)                # (14, 112, 64)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2, 2))(x)                                              # (7, 56, 64)
    x = Conv2D(128, (3, 3), padding='same', use_bias=False)(x)               # (7, 56, 128)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((7, 1))(x)                                              # (1, 56, 128): chỉ gộp chiều cao, giữ 56 cột

    # Ảnh gồm 8 ô rộng 28px, sau CNN mỗi ô còn 7 cột -> 56 cột = 8 ô x 7 cột
    x = Reshape((8, 7 * 128))(x)                                             # (8, 896)

    enc_out, f_h, f_c, b_h, b_c = Bidirectional(LSTM(units // 2, return_sequences=True, return_state=True))(x)
    state_h = Concatenate()([f_h, b_h])                                      # (256,)
    state_c = Concatenate()([f_c, b_c])                                      # (256,)

    # Decoder (LSTM + Additive Attention)
    dec_input = Input(shape=(MAX_OUTPUT_LENGTH,))
    emb = Embedding(VOCAB_SIZE, 64)(dec_input)
    dec_out = LSTM(units, return_sequences=True)(emb, initial_state=[state_h, state_c])

    context = AdditiveAttention()([dec_out, enc_out])
    merged = Concatenate()([dec_out, context])
    z = Dense(units, activation='relu')(merged)
    outputs = Dense(VOCAB_SIZE, activation='softmax', dtype='float32')(z)
    return Model(inputs=[img_input, dec_input], outputs=outputs)
