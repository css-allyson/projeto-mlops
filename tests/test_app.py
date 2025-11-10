import os
import pytest
from fastapi.testclient import TestClient
from pymongo.results import InsertOneResult
from bson import ObjectId

os.environ["ENV"] = "dev"


from app.app import app 


client = TestClient(app)

# =======================================================
# Teste 1: Endpoint Raiz (Boa prática)
# =======================================================
def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Basic ML App is running in dev mode"}

# =======================================================
# Teste 2: Endpoint de Predição (Happy Path)
# =======================================================
def test_predict_happy_path(mocker):
    """
    Testa o endpoint /predict, mockando as dependências externas 
    (o modelo e o banco de dados) para um teste de unidade rápido.
    """
    
    # ---- 1. Preparação (Mocks) ----
    
    mock_model_output = ("neutral_statement", {"certainty": 0.1, "confusion": 0.2, "neutral_statement": 0.7})
    

    mocker.patch.dict(
        "app.app.MODELS",
        {
            "confusion-v1": mocker.MagicMock(
                predict=mocker.MagicMock(return_value=mock_model_output)
            )
        },
    )

    mock_id = ObjectId() # Criamos um ID fixo para o teste
    
    # Esta função simula o pymongo: ela recebe um documento e ADICIONA o _id
    def insert_side_effect(document_to_insert):
        document_to_insert['_id'] = mock_id
        return InsertOneResult(inserted_id=mock_id, acknowledged=True)

    mock_collection = mocker.MagicMock(
        # Usamos side_effect para rodar nossa função em vez de só retornar um valor
        insert_one=mocker.MagicMock(side_effect=insert_side_effect)
    )
    
    # O resto do mock permanece igual:
    mocker.patch("app.app.collection", mock_collection)

    # ---- 2. Execução ----
    
    test_text = "Isso é um texto de teste"
    response = client.post(f"/predict?text={test_text}")

    # ---- 3. Verificação (Asserts) ----
    
    assert response.status_code == 200
    

    data = response.json()
    assert data["text"] == test_text
    assert data["owner"] == "dev_user"
    assert data["id"] is not None
    assert "predictions" in data
    assert "confusion-v1" in data["predictions"]
    assert data["predictions"]["confusion-v1"]["top_intent"] == "neutral_statement"


    mock_collection.insert_one.assert_called_once()
    
    call_args = mock_collection.insert_one.call_args[0][0] 
    assert call_args["text"] == test_text
    assert call_args["owner"] == "dev_user"
    assert "timestamp" in call_args

# =======================================================
# Teste 3: Teste de Input Inválido (FastAPI deve tratar)
# =======================================================
def test_predict_missing_text():
    response = client.post("/predict")
    
    
    assert response.status_code == 422
    assert "missing" in response.text