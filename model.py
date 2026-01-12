from keras.models import Model
from keras.layers import Flatten, Dense
from keras.applications import VGG16
from keras import optimizers


def getModel(path=None):  # Thêm giá trị mặc định cho path

    model_vgg19_conv = VGG16(weights='imagenet',
                             include_top=False,
                             input_shape=(128, 128, 3))
    for layer in model_vgg19_conv.layers:
        layer.trainable = False
    input = model_vgg19_conv.input
    output_vgg19_conv = model_vgg19_conv.output  # Lấy output cuối cùng của VGG19 Conv Base
    # Add the fully-connected layers
    x = Flatten(name='flatten')(output_vgg19_conv)
    x = Dense(4096, activation='relu', name='fc1')(x)
    x = Dense(4096, activation='relu', name='fc2')(x)
    x = Dense(2, activation='softmax', name='predictions')(x)
    model = Model(inputs=input, outputs=x)
    model.compile(optimizer=optimizers.Nadam(learning_rate=1e-4),
                  loss='categorical_crossentropy',  # Đổi loss cho phù hợp với softmax (2 classes)
                  metrics=['accuracy'])  # Metrics là list

    if path:
        print('load check point: ' + path)
        try:
            # Thêm tham số 'by_name=True' để bỏ qua lỗi mismatch về số lượng lớp
            model.load_weights(path, by_name=True)
            print("Trọng số đã được tải thành công!")
        except Exception as e:
            # In ra lỗi nếu vẫn không tải được
            print(f"Lỗi khi tải trọng số: {e}")
            print("Kiểm tra lại tên các lớp và kiến trúc mô hình.")

    return model