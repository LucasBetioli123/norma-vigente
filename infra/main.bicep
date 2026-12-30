// Azure AI Search + Azure OpenAI (chat e embeddings) para o RAG de normas.
//   az group create -n rg-rag-normas -l eastus2
//   az deployment group create -g rg-rag-normas -f infra/main.bicep
targetScope = 'resourceGroup'

param location string = resourceGroup().location
param prefix string = 'ragnormas'
@allowed(['free', 'basic', 'standard'])
param searchSku string = 'basic'

var suffix = uniqueString(resourceGroup().id)

resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: '${prefix}-search-${suffix}'
  location: location
  sku: { name: searchSku }
  properties: {
    replicaCount: 1
    partitionCount: 1
    semanticSearch: searchSku == 'free' ? 'disabled' : 'free'
  }
}

resource openai 'Microsoft.CognitiveServices/accounts@2024-10-01' = {
  name: '${prefix}-aoai-${suffix}'
  location: location
  kind: 'OpenAI'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: '${prefix}-aoai-${suffix}'
    publicNetworkAccess: 'Enabled'
  }
}

resource chat 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = {
  parent: openai
  name: 'gpt-5.4-mini'
  sku: { name: 'GlobalStandard', capacity: 10 }
  properties: {
    model: { format: 'OpenAI', name: 'gpt-5.4-mini', version: '2026-03-17' }
  }
}

resource embeddings 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = {
  parent: openai
  name: 'text-embedding-3-small'
  dependsOn: [chat]
  sku: { name: 'Standard', capacity: 10 }
  properties: {
    model: { format: 'OpenAI', name: 'text-embedding-3-small', version: '1' }
  }
}

output AZURE_SEARCH_ENDPOINT string = 'https://${search.name}.search.windows.net'
output AZURE_OPENAI_ENDPOINT string = openai.properties.endpoint
output searchServiceName string = search.name
output openaiAccountName string = openai.name
