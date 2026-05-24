pipeline {
    agent {
        docker {
            image 'agent-aiservice:latest'
            args '-v /var/run/docker.sock:/var/run/docker.sock -v uv_cache:/uv-cache --network jenkins-net'
        }
    }

    environment {
        DOCKER_IMAGE  = "aiservice-app"
        DOCKER_TAG    = "${env.BUILD_NUMBER}"
        UV_CACHE_DIR  = "/uv-cache"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Install Dependencies') {
            steps {
                sh 'uv sync --frozen --extra dev'
            }
        }

        stage('Test') {
            steps {
                sh 'cp .env.example .env'
                sh 'uv run pytest --junitxml=reports/junit.xml --cov=app --cov-report=xml'
            }
            post {
                always {
                    junit 'reports/junit.xml'
                }
            }
        }

        stage('SonarQube Analysis') {
            steps {
                withSonarQubeEnv('SonarQube') {
                    sh '''
                        sonar-scanner \
                          -Dsonar.projectKey=NovaTaskAIService \
                          -Dsonar.projectName=NovaTaskAIService \
                          -Dsonar.sources=app \
                          -Dsonar.tests=tests \
                          -Dsonar.python.coverage.reportPaths=coverage.xml \
                          -Dsonar.python.xunit.reportPath=reports/junit.xml \
                          -Dsonar.exclusions=**/__pycache__/**,alembic/versions/**
                    '''
                }
            }
        }

        stage('Build Docker Image') {
            steps {
                sh "docker build -t ${DOCKER_IMAGE}:${DOCKER_TAG} ."
                sh "docker tag ${DOCKER_IMAGE}:${DOCKER_TAG} ${DOCKER_IMAGE}:latest"
            }
        }

        stage('Deploy') {
            environment {
                NVIDIA_API_KEY            = credentials('nvidia-api-key')
                GROQ_API_KEY              = credentials('groq-api-key')
                CLOUDFLARE_API_TOKEN      = credentials('cloudflare-api-token')
                CLOUDFLARE_ACCOUNT_ID     = credentials('cloudflare-account-id')
                NOVATASK_INTERNAL_API_KEY = credentials('novatask-internal-api-key')
            }
            steps {
                sh "docker compose up -d ai-api ai-events"
            }
        }
    }

    post {
        success {
            echo 'AI service pipeline succeeded!'
        }
        failure {
            echo 'AI service pipeline failed!'
        }
    }
}
