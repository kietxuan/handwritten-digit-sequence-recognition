"""Architecture extracted from the original experiment notebook."""
from keras.models import Model
from keras.layers import (Input, Conv2D, MaxPooling2D, Permute, Reshape, Dense, Embedding, GRU, Bidirectional, AdditiveAttention, Concatenate, BatchNormalization, Dropout)


def build_cnn_bigru_attention(img_shape, max_output_length, vocab_size):
    IMG_SHAPE = img_shape
    MAX_OUTPUT_LENGTH = max_output_length
    VOCAB_SIZE = vocab_size
    units = 128

    # Encoder (CNN + Bidirectional GRU)
    img_input = Input(shape=IMG_SHAPE)                    # (28, 224, 1)
    x = Conv2D(32, (3, 3), padding='same', activation='relu')(img_input)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)                         # (14, 112, 32)
    x = Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)                         # (7, 56, 64)
    x = Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((7, 1))(x)                         # (1, 56, 128)

    # Chuyển feature map thành chuỗi từ trái sang phải, giữ 56 vị trí ngang.
    h, w, c = x.shape[1], x.shape[2], x.shape[3]
    x = Permute((2, 1, 3))(x)
    x = Reshape((w, h * c))(x)                          # (56, 128)


    enc_out, forward_h, backward_h = Bidirectional(
        GRU(units // 2, return_sequences=True, return_state=True),
        merge_mode='concat'
    )(x)
    state_h = Concatenate()([forward_h, backward_h])    # (batch, 128)

    # Decoder (GRU + Additive Attention)
    dec_input = Input(shape=(MAX_OUTPUT_LENGTH,))
    emb = Embedding(VOCAB_SIZE, 64)(dec_input)
    dec_out = GRU(units, return_sequences=True)(emb, initial_state=[state_h])

    context = AdditiveAttention()([dec_out, enc_out])
    merged = Concatenate()([dec_out, context])
    z = Dense(256, activation='relu')(merged)
    outputs = Dense(VOCAB_SIZE, activation='softmax', dtype='float32')(z)
    return Model(inputs=[img_input, dec_input], outputs=outputs)
