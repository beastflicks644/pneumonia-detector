from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
from torchvision import transforms, models
from timm import create_model
try:
    from timm.layers import trunc_normal_
except ImportError:
    from timm.models.layers import trunc_normal_
from PIL import Image
import io

app = Flask(__name__)

# ── Exact model classes from your Colab ─────────────────────

class CNNBackbone(nn.Module):
    def __init__(self):
        super(CNNBackbone, self).__init__()
        resnet = models.resnet50(weights=None)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])
        self.conv_reduce = nn.Conv2d(2048, 512, kernel_size=1)

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.conv_reduce(x)
        return x

class AttentionFusion(nn.Module):
    def __init__(self, channels=512):
        super(AttentionFusion, self).__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels//8, 1),
            nn.ReLU(),
            nn.Conv2d(channels//8, channels, 1),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_att(x)
        x = x * ca
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_att(sa_input)
        x = x * sa
        return x

class ViTBackbone(nn.Module):
    def __init__(self):
        super(ViTBackbone, self).__init__()
        self.base_vit = create_model('vit_base_patch16_224', pretrained=False)
        self.embed_dim = self.base_vit.embed_dim
        num_patches_fused = 7 * 7
        self.proj_features = nn.Conv2d(512, self.embed_dim, kernel_size=3, stride=1, padding=1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        trunc_normal_(self.cls_token, std=.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches_fused + 1, self.embed_dim))
        trunc_normal_(self.pos_embed, std=.02)
        self.blocks = self.base_vit.blocks
        self.norm = self.base_vit.norm
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        B = x.shape[0]
        x = self.proj_features(x)
        x = x.flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed
        x = self.blocks(x)
        x = self.norm(x)
        x = self.dropout(x)
        return x[:, 0]

class HATRModel(nn.Module):
    def __init__(self, num_classes=2):
        super(HATRModel, self).__init__()
        self.cnn = CNNBackbone()
        self.att_fusion = AttentionFusion()
        self.vit = ViTBackbone()
        self.fc = nn.Linear(self.vit.embed_dim, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        cnn_out = self.cnn(x)
        fused = self.att_fusion(cnn_out)
        vit_out = self.vit(fused)
        vit_out = self.dropout(vit_out)
        logits = self.fc(vit_out)
        return logits

# ── Load weights ─────────────────────────────────────────────
print("Loading model...")
model = HATRModel(num_classes=2)
model.load_state_dict(torch.load(
    'model/pneumonia_model_weights.pth',
    map_location=torch.device('cpu')
))
model.eval()
print("✅ Model loaded!")

# ── Exact transforms from your Colab ─────────────────────────
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

CLASSES = ['Normal', 'Pneumonia']

def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return transform(img).unsqueeze(0)

# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'xray' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['xray']
    img_tensor = preprocess(file.read())

    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item()

    return jsonify({
        'result': CLASSES[pred_idx],
        'confidence': f'{confidence * 100:.1f}%'
    })

if __name__ == '__main__':
    app.run(debug=True)