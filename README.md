# Document Label

An intelligent document labeling system that uses AI-powered analysis to automatically extract, suggest, and manage labels for documents. The system employs semantic search and natural language processing to provide smart document organization and retrieval.

## 🏗️ Architecture

This project follows a microservices architecture with the following components:

### Backend Services

- **API Gateway** (Spring Boot) - Main entry point that routes requests to appropriate services
- **Database Service** (FastAPI) - Manages document and label CRUD operations
- **Embedding Service** (FastAPI) - Handles document embeddings and semantic search using ChromaDB
- **Labeling Service** (FastAPI) - Extracts labels, keywords, and generates document summaries using NLP

### Frontend

- **Angular Application** - Modern web interface for document management and labeling

### Infrastructure

- **PostgreSQL** - Primary relational database for documents and labels
- **ChromaDB** - Vector database for document embeddings and semantic search
- **pgAdmin** - Database management interface

## 🚀 Technology Stack

- **Backend**: Spring Boot 3.5.4 (Java 17), FastAPI (Python)
- **Frontend**: Angular
- **Databases**: PostgreSQL, ChromaDB
- **Containerization**: Docker & Docker Compose
- **Build Tools**: Maven, npm/ng

## 📋 Prerequisites

- Docker & Docker Compose
- Java 17 or higher
- Python 3.8+
- Node.js and npm
- Angular CLI
- Maven (included via mvnw)

## 🛠️ Installation & Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd document_label
```

### 2. Start Infrastructure Services

Start PostgreSQL, ChromaDB, and pgAdmin:

```bash
docker-compose up -d
```

This will start:
- PostgreSQL on port 5432
- pgAdmin on port 5050 (admin@example.com / admin)
- ChromaDB on port 8000

### 3. Start All Services (Automated)

Use the included PowerShell script to start all services:

```powershell
.\start-project.ps1
```

This script will:
1. Start Docker services (if needed)
2. Launch API Gateway (Spring Boot) on port 8080
3. Start Angular frontend on port 4200
4. Start Python backend services

### 4. Manual Service Startup (Alternative)

#### API Gateway
```bash
cd api-gateway
.\mvnw spring-boot:run
```

#### Backend Services
```powershell
.\start-services.ps1
```

#### Frontend
```bash
cd fr
ng serve
```

## 🌐 Service Endpoints

| Service | URL | Description |
|---------|-----|-------------|
| Frontend | http://localhost:4200 | Angular web application |
| API Gateway | http://localhost:8080 | Main API entry point |
| Database Service | http://localhost:8003 | Document/Label CRUD API |
| Embedding Service | http://localhost:8001 | Semantic search & embeddings |
| Labeling Service | http://localhost:8002 | Label extraction & summarization |
| PostgreSQL | localhost:5432 | Database (user/password) |
| pgAdmin | http://localhost:5050 | Database management UI |
| ChromaDB | http://localhost:8000 | Vector database |

## 📊 Database Schema

The system uses three main tables:

- **documents** - Stores document metadata, content, and summaries
- **labels** - Unique label definitions
- **document_labels** - Many-to-many relationship between documents and labels

See [init.sql](init.sql) for complete schema.

## 🔑 Key Features

### Document Management
- Upload and process PDF documents
- Extract text content automatically
- Generate AI-powered summaries
- Full-text search capabilities

### Intelligent Labeling
- Automatic label extraction using NLP
- Keyword identification
- Semantic search for similar documents
- Label suggestions based on document content
- Duplicate document detection

### Semantic Search
- Vector-based document similarity
- ChromaDB integration for fast retrieval
- Content normalization and embedding

## 📁 Project Structure

```
document_label/
├── api-gateway/              # Spring Boot API Gateway
│   ├── src/
│   └── pom.xml
├── document_label_service/   # Python backend services
│   ├── database/            # Database service (FastAPI)
│   ├── embedding_service/   # Embedding & semantic search
│   └── labeling_service/    # Label extraction & NLP
├── fr/                      # Angular frontend
│   └── src/
├── PoC/                     # Proof of concept scripts
├── doc/                     # Documentation
├── docker-compose.yaml      # Container orchestration
├── init.sql                # Database initialization
├── start-project.ps1       # Main startup script
└── start-services.ps1      # Backend services startup
```

## 🧪 Development

### Running Tests

#### Java (API Gateway)
```bash
cd api-gateway
.\mvnw test
```

#### Python Services
```bash
cd document_label_service/database
pytest
```

### Database Access

**pgAdmin**: 
- URL: http://localhost:5050
- Email: admin@example.com
- Password: admin

**Direct PostgreSQL**:
```bash
psql -h localhost -p 5432 -U user -d document_db
```
Password: `password`

## 🔧 Configuration

### API Gateway
Configuration in [api-gateway/src/main/resources/application.properties](api-gateway/src/main/resources/application.properties)

### Python Services
Environment variables and configuration in respective `main.py` files

### Docker Services
Modify [docker-compose.yaml](docker-compose.yaml) for container configurations

## 🐛 Troubleshooting

### Services Won't Start
- Ensure Docker is running
- Check if ports 4200, 5432, 5050, 8000, 8001, 8002, 8003, 8080 are available
- Verify Java 17 and Python 3.8+ are installed

### Database Connection Issues
- Wait 10-15 seconds after `docker-compose up` for PostgreSQL to initialize
- Check Docker logs: `docker-compose logs postgres`

### Frontend Build Errors
- Ensure Angular CLI is installed: `npm install -g @angular/cli`
- Clear npm cache: `npm cache clean --force`

## 📝 API Examples

### Upload and Analyze Document
```bash
curl -X POST http://localhost:8002/analyze-document \
  -F "file=@document.pdf"
```

### Search Documents by Label
```bash
curl -X POST http://localhost:8003/search-documents-by-label \
  -H "Content-Type: application/json" \
  -d '{"query": "contract", "limit": 10}'
```

### Semantic Search
```bash
curl -X POST http://localhost:8001/semantic-search \
  -H "Content-Type: application/json" \
  -d '{"query": "legal documents", "limit": 5}'
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 License

[Add your license information here]

## 👥 Authors

[Add author information here]

## 🙏 Acknowledgments

- Spring Cloud Gateway for API routing
- FastAPI for Python microservices
- ChromaDB for vector storage
- Stanza/NLP libraries for text processing
